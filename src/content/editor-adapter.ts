export interface TextAndCaret {
  text: string;
  caretOffset: number;
}

export interface TextRange {
  start: number;
  end: number;
}

interface DomPosition {
  node: Node;
  offset: number;
}

interface HighlightRegistryLike {
  set(name: string, highlight: unknown): void;
  delete(name: string): boolean;
}

const UNCERTAIN_HIGHLIGHT_NAME = 'voidinput-uncertain';
const HIGHLIGHT_STYLE_ID = 'voidinput-highlight-style';

const NON_TEXT_INPUT_TYPES = new Set<string>([
  'button',
  'submit',
  'reset',
  'image',
  'checkbox',
  'radio',
  'file',
  'range',
  'color',
  'date',
  'datetime-local',
  'month',
  'time',
  'week',
  'hidden',
]);

const BLOCK_TAGS = new Set<string>([
  'P',
  'DIV',
  'LI',
  'H1',
  'H2',
  'H3',
  'H4',
  'H5',
  'H6',
  'BLOCKQUOTE',
  'PRE',
  'TD',
  'TH',
  'DT',
  'DD',
]);

function isElementNode(target: EventTarget | null): target is HTMLElement {
  if (!target || typeof target !== 'object') {
    return false;
  }
  const node = target as Node;
  if (node.nodeType !== 1) {
    return false;
  }
  const el = target as HTMLElement;
  const win = el.ownerDocument?.defaultView;
  if (win && typeof win.HTMLElement === 'function') {
    return el instanceof win.HTMLElement;
  }
  return typeof HTMLElement === 'undefined' || el instanceof HTMLElement;
}

export function isContentEditableElement(el: HTMLElement): boolean {
  if (el.isContentEditable === true) {
    return true;
  }
  let cur: HTMLElement | null = el;
  while (cur) {
    if (cur.hasAttribute('contenteditable')) {
      const attr = (cur.getAttribute('contenteditable') ?? '').trim().toLowerCase();
      if (attr === '' || attr === 'true' || attr === 'plaintext-only') {
        return true;
      }
      if (attr === 'false') {
        return false;
      }
    }
    cur = cur.parentElement;
  }
  return el.ownerDocument?.designMode === 'on';
}

function getContentEditableHost(el: HTMLElement): HTMLElement | null {
  if (!isContentEditableElement(el)) {
    return null;
  }
  let host = el;
  let parent = el.parentElement;
  while (parent && isContentEditableElement(parent)) {
    host = parent;
    parent = parent.parentElement;
  }
  return host;
}

function shouldSkipSubtree(node: Node): boolean {
  if (node.nodeType !== 1) {
    return false;
  }
  const el = node as Element;
  const tag = el.tagName.toUpperCase();
  if (tag === 'SCRIPT' || tag === 'STYLE' || tag === 'NOSCRIPT') {
    return true;
  }
  if (el.getAttribute('contenteditable')?.toLowerCase() === 'false') {
    return true;
  }
  return false;
}

function collectTextNodes(container: HTMLElement): Text[] {
  const result: Text[] = [];
  const visit = (node: Node): void => {
    if (node.nodeType === 3) {
      result.push(node as Text);
      return;
    }
    if (node !== container && shouldSkipSubtree(node)) {
      return;
    }
    const children = node.childNodes;
    for (let i = 0; i < children.length; i++) {
      visit(children[i]);
    }
  };
  visit(container);
  return result;
}

function getActiveBlockContainer(host: HTMLElement, anchorNode: Node | null): HTMLElement {
  if (!anchorNode || (anchorNode !== host && !host.contains(anchorNode))) {
    return host;
  }
  let cur: HTMLElement | null =
    anchorNode.nodeType === 1 ? (anchorNode as HTMLElement) : anchorNode.parentElement;
  while (cur && cur !== host) {
    if (BLOCK_TAGS.has(cur.tagName.toUpperCase())) {
      return cur;
    }
    cur = cur.parentElement;
  }
  return host;
}

function getFlatOffset(container: HTMLElement, targetNode: Node, targetOffset: number): number {
  let total = 0;
  let found = false;

  const accumulateAll = (node: Node): void => {
    if (node.nodeType === 3) {
      total += (node as Text).length;
      return;
    }
    if (node !== container && shouldSkipSubtree(node)) {
      return;
    }
    const children = node.childNodes;
    for (let i = 0; i < children.length; i++) {
      accumulateAll(children[i]);
    }
  };

  const visit = (node: Node): void => {
    if (found) {
      return;
    }
    if (node === targetNode) {
      if (node.nodeType === 3) {
        total += Math.max(0, Math.min(targetOffset, (node as Text).length));
      } else {
        const children = node.childNodes;
        const limit = Math.max(0, Math.min(targetOffset, children.length));
        for (let i = 0; i < limit; i++) {
          accumulateAll(children[i]);
        }
      }
      found = true;
      return;
    }
    if (node.nodeType === 3) {
      total += (node as Text).length;
      return;
    }
    if (node !== container && shouldSkipSubtree(node)) {
      return;
    }
    const children = node.childNodes;
    for (let i = 0; i < children.length; i++) {
      visit(children[i]);
      if (found) {
        return;
      }
    }
  };

  visit(container);
  return total;
}

function resolveOffsetPosition(
  textNodes: Text[],
  container: HTMLElement,
  targetOffset: number,
  preferNextAtBoundary: boolean
): DomPosition {
  if (textNodes.length === 0) {
    return { node: container, offset: 0 };
  }

  let totalLen = 0;
  for (const tn of textNodes) {
    totalLen += tn.length;
  }
  const clamped = Math.max(0, Math.min(targetOffset, totalLen));

  let acc = 0;
  for (let i = 0; i < textNodes.length; i++) {
    const tn = textNodes[i];
    const len = tn.length;
    const isLast = i === textNodes.length - 1;
    if (preferNextAtBoundary) {
      if (clamped < acc + len || (isLast && clamped <= acc + len)) {
        return { node: tn, offset: Math.max(0, clamped - acc) };
      }
    } else if (clamped <= acc + len) {
      return { node: tn, offset: Math.max(0, clamped - acc) };
    }
    acc += len;
  }

  const last = textNodes[textNodes.length - 1];
  return { node: last, offset: last.length };
}

function isInputOrTextarea(
  el: HTMLElement
): el is HTMLInputElement | HTMLTextAreaElement {
  const tag = el.tagName.toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA';
}

function dispatchSafeInputEvent(target: HTMLElement, data: string): void {
  const win = target.ownerDocument?.defaultView;
  const InputEventCtor = win?.InputEvent ?? (typeof InputEvent !== 'undefined' ? InputEvent : undefined);
  if (typeof InputEventCtor === 'function') {
    try {
      target.dispatchEvent(
        new InputEventCtor('input', {
          bubbles: true,
          cancelable: false,
          inputType: 'insertText',
          data,
        })
      );
      return;
    } catch {
      // Fallback to generic Event below
    }
  }
  target.dispatchEvent(new Event('input', { bubbles: true }));
}

function ensureHighlightStyleInjected(doc: Document): void {
  if (doc.getElementById(HIGHLIGHT_STYLE_ID)) {
    return;
  }
  const styleEl = doc.createElement('style');
  styleEl.id = HIGHLIGHT_STYLE_ID;
  styleEl.textContent = `::highlight(${UNCERTAIN_HIGHLIGHT_NAME}) {
  text-decoration: underline dotted rgba(99, 102, 241, 0.8);
  text-underline-offset: 3px;
  background-color: rgba(99, 102, 241, 0.08);
}`;
  (doc.head ?? doc.documentElement)?.appendChild(styleEl);
}

function normalizeNbsp(text: string): string {
  return text.indexOf('\u00a0') === -1 ? text : text.replace(/\u00a0/g, ' ');
}

/**
 * Unified DOM editor adapter supporting:
 * - `<input>` and `<textarea>` (React/Vue controlled-input compatible)
 * - `contenteditable` editors (ProseMirror / Lexical / Slate compatible)
 * - Zero-DOM-mutation uncertain range underlines via CSS Custom Highlight API
 *
 * All operations are exposed both as static methods and instance methods.
 */
export class EditorAdapter {
  static isEditableElement(el: EventTarget | null): el is HTMLElement {
    if (!isElementNode(el)) {
      return false;
    }
    const tag = el.tagName.toUpperCase();
    if (tag === 'TEXTAREA') {
      return true;
    }
    if (tag === 'INPUT') {
      const type = (
        el.getAttribute('type') ??
        (el as HTMLInputElement).type ??
        'text'
      )
        .trim()
        .toLowerCase();
      return !NON_TEXT_INPUT_TYPES.has(type);
    }
    return isContentEditableElement(el);
  }

  static isMultiline(el: HTMLElement): boolean {
    const tag = el.tagName.toUpperCase();
    if (tag === 'TEXTAREA') {
      return true;
    }
    if (tag === 'INPUT') {
      return false;
    }
    const host = getContentEditableHost(el) ?? el;
    if (
      el.getAttribute('aria-multiline') === 'false' ||
      host.getAttribute('aria-multiline') === 'false'
    ) {
      return false;
    }
    return isContentEditableElement(el);
  }

  static getTextAndCaret(el: HTMLElement): TextAndCaret | null {
    if (!EditorAdapter.isEditableElement(el)) {
      return null;
    }

    if (isInputOrTextarea(el)) {
      const value = el.value ?? '';
      const caretOffset =
        typeof el.selectionStart === 'number' ? el.selectionStart : value.length;
      return { text: value, caretOffset };
    }

    const doc = el.ownerDocument;
    const host = getContentEditableHost(el) ?? el;
    const sel = doc?.getSelection?.() ?? doc?.defaultView?.getSelection?.() ?? null;

    if (sel && sel.rangeCount > 0) {
      const range = sel.getRangeAt(0);
      if (range.startContainer === host || host.contains(range.startContainer)) {
        const block = getActiveBlockContainer(host, range.startContainer);
        const textNodes = collectTextNodes(block);
        const text = normalizeNbsp(textNodes.map((n) => n.data).join(''));
        const useFocus =
          !sel.isCollapsed &&
          sel.focusNode &&
          (sel.focusNode === block || block.contains(sel.focusNode));
        const anchorNode = useFocus ? sel.focusNode! : range.startContainer;
        const anchorOffset = useFocus ? sel.focusOffset : range.startOffset;
        const caretOffset = getFlatOffset(block, anchorNode, anchorOffset);
        return { text, caretOffset };
      }
    }

    if (doc?.activeElement === host || host.contains(doc?.activeElement ?? null)) {
      const textNodes = collectTextNodes(host);
      const text = normalizeNbsp(textNodes.map((n) => n.data).join(''));
      return { text, caretOffset: text.length };
    }

    return null;
  }

  static replaceRange(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number
  ): boolean {
    if (!EditorAdapter.isEditableElement(el)) {
      return false;
    }

    const doc = el.ownerDocument;
    if (!doc) {
      return false;
    }

    if (isInputOrTextarea(el)) {
      if (el.disabled || el.readOnly) {
        return false;
      }

      if (doc.activeElement !== el) {
        el.focus?.({ preventScroll: true });
      }

      const value = el.value ?? '';
      const safeStart = Math.max(0, Math.min(start, value.length));
      const safeEnd = Math.max(safeStart, Math.min(end, value.length));
      const oldSlice = value.slice(safeStart, safeEnd);
      const expectedValue =
        value.slice(0, safeStart) + replacement + value.slice(safeEnd);
      const targetCaret =
        newCaretOffset !== undefined
          ? Math.max(0, Math.min(newCaretOffset, expectedValue.length))
          : safeStart + replacement.length;

      // Compute minimal prefix/suffix diff to avoid replacing unchanged prefix text
      let commonPrefix = 0;
      const minLen = Math.min(oldSlice.length, replacement.length);
      while (
        commonPrefix < minLen &&
        oldSlice.charCodeAt(commonPrefix) === replacement.charCodeAt(commonPrefix)
      ) {
        commonPrefix++;
      }
      let commonSuffix = 0;
      while (
        commonSuffix < minLen - commonPrefix &&
        oldSlice.charCodeAt(oldSlice.length - 1 - commonSuffix) ===
          replacement.charCodeAt(replacement.length - 1 - commonSuffix)
      ) {
        commonSuffix++;
      }

      const diffStart = safeStart + commonPrefix;
      const diffEnd = safeEnd - commonSuffix;
      const diffReplacement = replacement.slice(
        commonPrefix,
        replacement.length - commonSuffix
      );

      if (diffStart === diffEnd && diffReplacement.length === 0) {
        if (el.selectionStart !== targetCaret || el.selectionEnd !== targetCaret) {
          el.setSelectionRange?.(targetCaret, targetCaret);
        }
        return true;
      }

      el.setSelectionRange?.(diffStart, diffEnd);

      let applied = false;
      if (typeof doc.execCommand === 'function') {
        try {
          doc.execCommand('insertText', false, diffReplacement);
          if (el.value === expectedValue) {
            applied = true;
          }
        } catch {
          applied = false;
        }
      }

      if (!applied) {
        const win = doc.defaultView;
        const proto =
          el.tagName.toUpperCase() === 'TEXTAREA'
            ? win?.HTMLTextAreaElement?.prototype ?? HTMLTextAreaElement.prototype
            : win?.HTMLInputElement?.prototype ?? HTMLInputElement.prototype;
        const valueSetter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (valueSetter) {
          valueSetter.call(el, expectedValue);
        } else {
          el.value = expectedValue;
        }
        dispatchSafeInputEvent(el, diffReplacement);
      }

      const isOutOfBandInputEdit = targetCaret !== diffStart + diffReplacement.length;
      if (el.selectionStart !== targetCaret || el.selectionEnd !== targetCaret) {
        el.setSelectionRange?.(targetCaret, targetCaret);
      }
      if (isOutOfBandInputEdit && typeof queueMicrotask === 'function') {
        queueMicrotask(() => {
          if (
            doc.activeElement === el &&
            el.value === expectedValue &&
            (el.selectionStart !== targetCaret || el.selectionEnd !== targetCaret)
          ) {
            el.setSelectionRange?.(targetCaret, targetCaret);
          }
        });
      }
      return true;
    }

    // contenteditable path
    if (
      el.getAttribute('aria-disabled') === 'true' ||
      el.getAttribute('aria-readonly') === 'true'
    ) {
      return false;
    }

    const host = getContentEditableHost(el) ?? el;
    if (doc.activeElement !== host && !host.contains(doc.activeElement)) {
      host.focus?.({ preventScroll: true });
    }

    const sel = doc.getSelection?.() ?? doc.defaultView?.getSelection?.() ?? null;
    const activeAnchor =
      sel &&
      sel.rangeCount > 0 &&
      (sel.getRangeAt(0).startContainer === host || host.contains(sel.getRangeAt(0).startContainer))
        ? sel.getRangeAt(0).startContainer
        : null;
    const block = getActiveBlockContainer(host, activeAnchor);
    const textNodes = collectTextNodes(block);
    // Normalize Chrome's NBSP (\u00A0) -> ASCII space so prefix/suffix diffs never break at English/CJK boundaries!
    const beforeText = normalizeNbsp(textNodes.map((n) => n.data).join(''));

    const safeStart = Math.max(0, Math.min(start, beforeText.length));
    const safeEnd = Math.max(safeStart, Math.min(end, beforeText.length));
    const oldSlice = beforeText.slice(safeStart, safeEnd);
    const normReplacement = normalizeNbsp(replacement);
    const expectedText =
      beforeText.slice(0, safeStart) + normReplacement + beforeText.slice(safeEnd);
    const targetCaret =
      newCaretOffset !== undefined
        ? Math.max(0, Math.min(newCaretOffset, expectedText.length))
        : safeStart + normReplacement.length;

    // Compute minimal common-prefix/suffix diff so modern rich editors (Lexical/ProseMirror/Slate)
    // only receive minimal edits instead of full-clause replacements on every keystroke!
    let commonPrefix = 0;
    const minLen = Math.min(oldSlice.length, normReplacement.length);
    while (
      commonPrefix < minLen &&
      oldSlice.charCodeAt(commonPrefix) === normReplacement.charCodeAt(commonPrefix)
    ) {
      commonPrefix++;
    }
    let commonSuffix = 0;
    while (
      commonSuffix < minLen - commonPrefix &&
      oldSlice.charCodeAt(oldSlice.length - 1 - commonSuffix) ===
        normReplacement.charCodeAt(normReplacement.length - 1 - commonSuffix)
    ) {
      commonSuffix++;
    }

    const diffStart = safeStart + commonPrefix;
    const diffEnd = safeEnd - commonSuffix;
    const diffReplacement = normReplacement.slice(
      commonPrefix,
      normReplacement.length - commonSuffix
    );

    if (diffStart === diffEnd && diffReplacement.length === 0) {
      if (sel) {
        const curCaret =
          sel.rangeCount > 0
            ? getFlatOffset(block, sel.getRangeAt(0).startContainer, sel.getRangeAt(0).startOffset)
            : -1;
        if (!sel.isCollapsed || curCaret !== targetCaret) {
          const caretPos = resolveOffsetPosition(textNodes, block, targetCaret, false);
          const caretRange = doc.createRange();
          caretRange.setStart(caretPos.node, caretPos.offset);
          caretRange.collapse(true);
          sel.removeAllRanges();
          sel.addRange(caretRange);
        }
      }
      return true;
    }

    const startPos = resolveOffsetPosition(
      textNodes,
      block,
      diffStart,
      diffStart < diffEnd
    );
    const endPos = resolveOffsetPosition(textNodes, block, diffEnd, false);

    const range = doc.createRange();
    range.setStart(startPos.node, startPos.offset);
    range.setEnd(endPos.node, endPos.offset);

    // Avoid unnecessary selection churn when selection is already collapsed at exact insertion offset
    const alreadyCollapsedAtInsert =
      diffStart === diffEnd &&
      sel !== null &&
      sel.isCollapsed &&
      sel.rangeCount > 0 &&
      getFlatOffset(block, sel.getRangeAt(0).startContainer, sel.getRangeAt(0).startOffset) ===
        diffStart;

    if (sel && !alreadyCollapsedAtInsert) {
      sel.removeAllRanges();
      sel.addRange(range);
    }

    let applied = false;
    let asyncFrameworkPending = false;
    let liveBlock: HTMLElement = block;
    if (typeof doc.execCommand === 'function') {
      let beforeInputPrevented = false;
      const onBeforeInputCheck = (ev: Event): void => {
        if (ev.defaultPrevented) {
          beforeInputPrevented = true;
        }
      };
      host.addEventListener('beforeinput', onBeforeInputCheck, false);
      try {
        const ok = doc.execCommand('insertText', false, diffReplacement);
        // Re-resolve active block if a rich editor (ProseMirror/Lexical/Quill/Slate) replaced the <p> node
        const postAnchor =
          sel &&
          sel.rangeCount > 0 &&
          (sel.getRangeAt(0).startContainer === host || host.contains(sel.getRangeAt(0).startContainer))
            ? sel.getRangeAt(0).startContainer
            : null;
        liveBlock = block.isConnected ? block : getActiveBlockContainer(host, postAnchor);
        const afterText = normalizeNbsp(
          collectTextNodes(liveBlock)
            .map((n) => n.data)
            .join('')
        );
        // Modern rich editors (Lexical, ProseMirror, TipTap, Slate) handle `beforeinput`, update DOM
        // (synchronously or on microtask), and call `beforeinput.preventDefault()`, which causes Chrome
        // to return `ok === false`. Never run raw DOM fallback when the edit already landed or the host
        // framework explicitly claimed `beforeinput` — doing so causes text duplication (e.g. "alal").
        if (
          afterText === expectedText ||
          beforeInputPrevented ||
          (ok &&
            afterText !== beforeText &&
            (diffReplacement !== '' || diffStart !== diffEnd))
        ) {
          applied = true;
          asyncFrameworkPending = beforeInputPrevented && afterText !== expectedText;
        }
      } catch {
        applied = false;
      } finally {
        host.removeEventListener('beforeinput', onBeforeInputCheck, false);
      }
    }

    if (!applied) {
      if (startPos.node === endPos.node && startPos.node.nodeType === 3) {
        (startPos.node as Text).replaceData(
          startPos.offset,
          endPos.offset - startPos.offset,
          diffReplacement
        );
      } else {
        range.deleteContents();
        if (diffReplacement.length > 0) {
          range.insertNode(doc.createTextNode(diffReplacement));
        }
      }
      dispatchSafeInputEvent(host, diffReplacement);
      liveBlock = block.isConnected ? block : host;
    }

    const restoreCaretOnBlock = (targetBlock: HTMLElement): void => {
      if (!sel) return;
      const updatedNodes = collectTextNodes(targetBlock);
      const actualCaret =
        sel.rangeCount > 0 &&
        (sel.getRangeAt(0).startContainer === targetBlock ||
          targetBlock.contains(sel.getRangeAt(0).startContainer))
          ? getFlatOffset(
              targetBlock,
              sel.getRangeAt(0).startContainer,
              sel.getRangeAt(0).startOffset
            )
          : -1;
      if (!applied || !sel.isCollapsed || actualCaret !== targetCaret) {
        const caretPos = resolveOffsetPosition(
          updatedNodes,
          targetBlock,
          targetCaret,
          false
        );
        const caretRange = doc.createRange();
        caretRange.setStart(caretPos.node, caretPos.offset);
        caretRange.collapse(true);
        sel.removeAllRanges();
        sel.addRange(caretRange);
      }
    };

    // Verify actual caret position inside liveBlock so caret never jumps back to a previous word,
    // EXCEPT synchronously when an async editor framework (Lexical/Slate) intercepted beforeinput
    // and has not flushed its DOM update yet (touching Selection against stale DOM pulls caret back).
    if (sel && !asyncFrameworkPending) {
      restoreCaretOnBlock(liveBlock);
    }

    // Out-of-band edit guard: when we patched an EARLIER word before the caret (e.g. Layer 2 async
    // rescore or retroactive flip), rich editors (Lexical/ProseMirror/Slate/React) often reconcile
    // Selection asynchronously to the end of `insertText` (the earlier patched word!). Verify on
    // microtask that once DOM matches `expectedText`, the caret is still at `targetCaret`.
    const isOutOfBandEdit = targetCaret !== diffStart + diffReplacement.length;
    if (sel && isOutOfBandEdit && typeof queueMicrotask === 'function') {
      const verifyCaretAfterFlush = (): boolean => {
        if (doc.activeElement !== host && !host.contains(doc.activeElement)) return true;
        const postSelAnchor =
          sel.rangeCount > 0 &&
          (sel.getRangeAt(0).startContainer === host || host.contains(sel.getRangeAt(0).startContainer))
            ? sel.getRangeAt(0).startContainer
            : null;
        const microBlock = liveBlock.isConnected
          ? liveBlock
          : getActiveBlockContainer(host, postSelAnchor);
        const microText = normalizeNbsp(
          collectTextNodes(microBlock)
            .map((n) => n.data)
            .join('')
        );
        if (microText === expectedText) {
          restoreCaretOnBlock(microBlock);
          return true;
        }
        return false;
      };
      queueMicrotask(() => {
        if (!verifyCaretAfterFlush() && typeof requestAnimationFrame === 'function') {
          requestAnimationFrame(() => {
            verifyCaretAfterFlush();
          });
        }
      });
    }

    return true;
  }

  static updateUncertainHighlights(el: HTMLElement, ranges: TextRange[]): void {
    const cssAny = (typeof CSS !== 'undefined' ? CSS : undefined) as
      | { highlights?: HighlightRegistryLike }
      | undefined;
    const HighlightCtor = (
      globalThis as unknown as {
        Highlight?: new (...ranges: AbstractRange[]) => unknown;
      }
    ).Highlight;

    if (!cssAny?.highlights || typeof HighlightCtor !== 'function') {
      return;
    }

    if (
      !ranges ||
      ranges.length === 0 ||
      isInputOrTextarea(el) ||
      !isContentEditableElement(el)
    ) {
      cssAny.highlights.delete(UNCERTAIN_HIGHLIGHT_NAME);
      return;
    }

    const doc = el.ownerDocument;
    if (!doc) {
      return;
    }

    ensureHighlightStyleInjected(doc);

    const host = getContentEditableHost(el) ?? el;
    const sel = doc.getSelection?.() ?? doc.defaultView?.getSelection?.() ?? null;
    const anchor =
      sel && sel.rangeCount > 0 && (sel.getRangeAt(0).startContainer === host || host.contains(sel.getRangeAt(0).startContainer))
        ? sel.getRangeAt(0).startContainer
        : null;
    const block = getActiveBlockContainer(host, anchor);
    const textNodes = collectTextNodes(block);
    const totalLen = textNodes.reduce((sum, n) => sum + n.length, 0);

    const domRanges: Range[] = [];
    for (const r of ranges) {
      const start = Math.max(0, Math.min(r.start, totalLen));
      const end = Math.max(start, Math.min(r.end, totalLen));
      if (end <= start) {
        continue;
      }
      const startPos = resolveOffsetPosition(textNodes, block, start, true);
      const endPos = resolveOffsetPosition(textNodes, block, end, false);
      const domRange = doc.createRange();
      domRange.setStart(startPos.node, startPos.offset);
      domRange.setEnd(endPos.node, endPos.offset);
      domRanges.push(domRange);
    }

    if (domRanges.length === 0) {
      cssAny.highlights.delete(UNCERTAIN_HIGHLIGHT_NAME);
      return;
    }

    cssAny.highlights.set(UNCERTAIN_HIGHLIGHT_NAME, new HighlightCtor(...domRanges));
  }

  isEditableElement(el: EventTarget | null): el is HTMLElement {
    return EditorAdapter.isEditableElement(el);
  }

  isMultiline(el: HTMLElement): boolean {
    return EditorAdapter.isMultiline(el);
  }

  getTextAndCaret(el: HTMLElement): TextAndCaret | null {
    return EditorAdapter.getTextAndCaret(el);
  }

  replaceRange(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number
  ): boolean {
    return EditorAdapter.replaceRange(
      el,
      start,
      end,
      replacement,
      newCaretOffset
    );
  }

  updateUncertainHighlights(el: HTMLElement, ranges: TextRange[]): void {
    EditorAdapter.updateUncertainHighlights(el, ranges);
  }
}

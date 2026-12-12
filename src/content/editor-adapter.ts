import { googleDocsAdapter, isGoogleDocsInputElement } from './google-docs-adapter';

export interface TextAndCaret {
  text: string;
  caretOffset: number;
}

export interface TextRange {
  start: number;
  end: number;
}

export interface AsyncSelectionSnapshot {
  startContainer: Node;
  startOffset: number;
  endContainer: Node;
  endOffset: number;
}

export type SelectionRangeInfo =
  | {
      kind: 'input';
      host: HTMLInputElement | HTMLTextAreaElement;
      isCollapsed: boolean;
      start: number;
      end: number;
      text: string;
    }
  | {
      kind: 'contenteditable';
      host: HTMLElement;
      isCollapsed: boolean;
      multiBlock: boolean;
      block: HTMLElement;
      endBlock: HTMLElement;
      start: number;
      end: number;
      endInEndBlock: number;
      text: string;
      domRange: Range;
    };

interface DomPosition {
  node: Node;
  offset: number;
}

export type ContentUnit =
  | { kind: 'text'; node: Text; length: number }
  | { kind: 'br'; node: HTMLBRElement; length: 1 };

interface UnitsAndCaret {
  units: ContentUnit[];
  text: string;
  caretOffset: number;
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
  if (el.hasAttribute('data-voidinput-ui')) {
    return true;
  }
  if (el.getAttribute('contenteditable')?.toLowerCase() === 'false') {
    return true;
  }
  return false;
}

function getNodeIndex(node: Node): number {
  const parent = node.parentNode;
  if (!parent) return 0;
  const children = parent.childNodes;
  for (let i = 0; i < children.length; i++) {
    if (children[i] === node) return i;
  }
  return 0;
}

export function isBlockElement(node: Node | null): node is HTMLElement {
  return Boolean(
    node && node.nodeType === 1 && BLOCK_TAGS.has((node as Element).tagName.toUpperCase())
  );
}

function isEmptyOrPlaceholderNode(node: Node | null): boolean {
  if (!node) return true;
  if (node.nodeType === 1 && (node as Element).getAttribute('aria-hidden') === 'true') {
    return true;
  }
  return !(node.textContent ?? '');
}

interface ResolvedBlockAnchor {
  block: HTMLElement;
  localAnchor: Node | null;
  localOffset: number;
}

function resolveBlockAndAnchor(
  host: HTMLElement,
  anchorNode: Node | null,
  anchorOffset?: number
): ResolvedBlockAnchor {
  if (!anchorNode || (anchorNode !== host && !host.contains(anchorNode))) {
    let hasDirectInline = false;
    let firstBlock: HTMLElement | null = null;
    for (let i = 0; i < host.childNodes.length; i++) {
      const child = host.childNodes[i];
      if (shouldSkipSubtree(child)) continue;
      if (isBlockElement(child)) {
        if (!firstBlock) firstBlock = child;
      } else if (child.nodeType === 1 || (child.nodeType === 3 && (child as Text).length > 0)) {
        hasDirectInline = true;
        break;
      }
    }
    return {
      block: !hasDirectInline && firstBlock ? firstBlock : host,
      localAnchor: null,
      localOffset: 0,
    };
  }

  if (anchorNode === host && anchorOffset !== undefined) {
    const children = host.childNodes;
    if (anchorOffset < children.length) {
      const childAt = children[anchorOffset];
      const prevChild = anchorOffset > 0 ? children[anchorOffset - 1] : null;
      if (
        isBlockElement(childAt) &&
        (!prevChild || isBlockElement(prevChild) || isEmptyOrPlaceholderNode(prevChild))
      ) {
        return { block: childAt, localAnchor: childAt, localOffset: 0 };
      }
    } else if (anchorOffset === children.length && anchorOffset > 0) {
      const prevChild = children[anchorOffset - 1];
      if (isBlockElement(prevChild)) {
        return {
          block: prevChild,
          localAnchor: prevChild,
          localOffset: prevChild.childNodes.length,
        };
      }
    }
    return { block: host, localAnchor: host, localOffset: anchorOffset };
  }

  let cur: HTMLElement | null =
    anchorNode.nodeType === 1 ? (anchorNode as HTMLElement) : anchorNode.parentElement;
  while (cur && cur !== host) {
    if (BLOCK_TAGS.has(cur.tagName.toUpperCase())) {
      return { block: cur, localAnchor: anchorNode, localOffset: anchorOffset ?? 0 };
    }
    cur = cur.parentElement;
  }
  return { block: host, localAnchor: anchorNode, localOffset: anchorOffset ?? 0 };
}

export interface PendingAsyncFlushInfo {
  block: HTMLElement;
  endBlock?: HTMLElement;
  beforeText: string;
  beforeHostText?: string;
  isMultiBlock?: boolean;
  replaceStart: number;
  replaceEnd: number;
  expectedText: string;
  latestExpectedText: string;
  latestExpectedCaret: number;
  selectionCleared?: boolean;
  asyncSelectionRange?: AsyncSelectionSnapshot;
}

const BARE_MODIFIER_KEYS = new Set<string>([
  'Shift',
  'Control',
  'Meta',
  'Alt',
  'CapsLock',
  'AltGraph',
]);

export function isBareModifierKey(ev?: KeyboardEvent): boolean {
  return Boolean(ev && BARE_MODIFIER_KEYS.has(ev.key));
}

const hostEditGen = new WeakMap<HTMLElement, number>();
const hostAsyncFlushPending = new WeakMap<HTMLElement, number>();
const hostFrameworkMicrotaskPending = new WeakMap<HTMLElement, number>();
const hostExpectedAsyncText = new WeakMap<HTMLElement, PendingAsyncFlushInfo>();
const hostPendingOutsideRestore = new WeakMap<HTMLElement, (ev?: KeyboardEvent) => void>();
let nextFrameworkMicrotaskToken = 0;

function bumpHostEditGen(host: HTMLElement): number {
  const next = (hostEditGen.get(host) ?? 0) + 1;
  hostEditGen.set(host, next);
  hostAsyncFlushPending.delete(host);
  hostExpectedAsyncText.delete(host);
  hostPendingOutsideRestore.delete(host);
  return next;
}

function matchesBlockText(block: HTMLElement, targetText: string, host: HTMLElement): boolean {
  const plain = collectContentUnitsWithCaret(block, null, 0, false, host).text;
  if (plain === targetText) return true;
  if (targetText.length > plain.length) {
    return collectContentUnitsWithCaret(block, null, 0, true, host).text === targetText;
  }
  return false;
}

function findMisplacedInsertionOffset(
  beforeText: string,
  diffReplacement: string,
  diffStart: number,
  diffEnd: number,
  actualText: string,
  preferredOffset: number
): number {
  if (!diffReplacement || actualText.length !== beforeText.length + diffReplacement.length) {
    return -1;
  }
  let bestIdx = -1;
  let bestDist = Infinity;
  let from = 0;
  while (from <= beforeText.length) {
    const idx = actualText.indexOf(diffReplacement, from);
    if (idx === -1) break;
    if (
      idx !== diffStart &&
      (idx >= diffEnd || idx + diffReplacement.length <= diffStart) &&
      idx <= beforeText.length &&
      beforeText.slice(0, idx) + diffReplacement + beforeText.slice(idx) === actualText
    ) {
      const dist = Math.abs(idx - preferredOffset);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
    }
    from = idx + 1;
  }
  return bestIdx;
}

function isShadowRootNode(node: Node | null | undefined): node is ShadowRoot {
  if (!node || node.nodeType !== 11) {
    return false;
  }
  const sr = node as ShadowRoot;
  return Boolean(sr.host && typeof sr.host === 'object');
}

function isNodeInHost(host: HTMLElement, node: Node | null | undefined): boolean {
  return Boolean(node && (node === host || host.contains(node)));
}

function getDocumentSelection(doc: Document | null | undefined): Selection | null {
  return doc?.getSelection?.() ?? doc?.defaultView?.getSelection?.() ?? null;
}

export function getDeepActiveElement(doc: Document | null | undefined): Element | null {
  let active: Element | null = doc?.activeElement ?? null;
  if (!active?.shadowRoot) {
    return active;
  }
  const visited = new Set<Element>();
  while (active && !visited.has(active)) {
    visited.add(active);
    const shadowActive: Element | null = active.shadowRoot?.activeElement ?? null;
    if (!shadowActive || shadowActive === active) {
      break;
    }
    active = shadowActive;
  }
  return active;
}

export function collectAncestorShadowRoots(node: Node | null | undefined): ShadowRoot[] {
  if (!node) {
    return [];
  }
  const firstRoot = node.getRootNode?.();
  if (!isShadowRootNode(firstRoot)) {
    return [];
  }
  const roots: ShadowRoot[] = [firstRoot];
  const visited = new Set<Node>([node, firstRoot]);
  let cur: Node | null | undefined = firstRoot.host;
  while (cur && !visited.has(cur)) {
    visited.add(cur);
    const root = cur.getRootNode?.();
    if (!isShadowRootNode(root) || visited.has(root)) {
      break;
    }
    visited.add(root);
    roots.push(root);
    cur = root.host;
  }
  return roots;
}

export function getSelectionForNode(node: Node | null | undefined): Selection | null {
  if (!node) {
    return null;
  }
  const doc = node.nodeType === 9 ? (node as Document) : node.ownerDocument;
  const root = node.getRootNode?.();
  if (isShadowRootNode(root)) {
    const srWithSel = root as ShadowRoot & { getSelection?: () => Selection | null };
    if (typeof srWithSel.getSelection === 'function') {
      try {
        const srSel = srWithSel.getSelection();
        if (srSel) {
          return srSel;
        }
      } catch {
        // Fall back to document Selection below
      }
    }
  }
  return getDocumentSelection(doc);
}

type SelectionWithComposed = Selection & {
  getComposedRanges?: (...args: unknown[]) => StaticRange[];
  direction?: string;
};

function callGetComposedRanges(
  sel: SelectionWithComposed,
  shadowRoots: ShadowRoot[]
): StaticRange[] | undefined {
  if (typeof sel.getComposedRanges !== 'function') {
    return undefined;
  }
  try {
    return sel.getComposedRanges({ shadowRoots });
  } catch {
    if (shadowRoots.length > 0) {
      try {
        return sel.getComposedRanges(...shadowRoots);
      } catch {
        return undefined;
      }
    }
    return undefined;
  }
}

export interface HostSelectionRange {
  sel: Selection;
  range: Range;
  isCollapsed: boolean;
  focusNode: Node | null;
  focusOffset: number;
  anchorNode: Node | null;
  anchorOffset: number;
}

export function getSelectionRangeForHost(
  host: HTMLElement,
  opts?: { requireEndInHost?: boolean }
): HostSelectionRange | null {
  const doc = host.ownerDocument;
  if (!doc) {
    return null;
  }
  const requireEnd = Boolean(opts?.requireEndInHost);

  const primarySel = getSelectionForNode(host);
  if (primarySel && primarySel.rangeCount > 0) {
    const range = primarySel.getRangeAt(0);
    const startInHost = isNodeInHost(host, range.startContainer);
    const endInHost = !requireEnd || isNodeInHost(host, range.endContainer);
    if (startInHost && endInHost) {
      const isCollapsed =
        typeof primarySel.isCollapsed === 'boolean'
          ? primarySel.isCollapsed && range.collapsed
          : range.collapsed;
      const focusInHost = isNodeInHost(host, primarySel.focusNode);
      const anchorInHost = isNodeInHost(host, primarySel.anchorNode);
      return {
        sel: primarySel,
        range,
        isCollapsed,
        focusNode: focusInHost ? primarySel.focusNode : range.endContainer,
        focusOffset: focusInHost ? primarySel.focusOffset : range.endOffset,
        anchorNode: anchorInHost ? primarySel.anchorNode : range.startContainer,
        anchorOffset: anchorInHost ? primarySel.anchorOffset : range.startOffset,
      };
    }
  }

  const docSel = getDocumentSelection(doc) as SelectionWithComposed | null;
  if (docSel) {
    const shadowRoots = collectAncestorShadowRoots(host);
    if (shadowRoots.length > 0) {
      const composed = callGetComposedRanges(docSel, shadowRoots);
      if (composed && composed.length > 0) {
        const sr = composed[0];
        const startInHost = isNodeInHost(host, sr.startContainer);
        const endInHost = !requireEnd || isNodeInHost(host, sr.endContainer);
        if (startInHost && endInHost) {
          try {
            const liveRange = doc.createRange();
            liveRange.setStart(sr.startContainer, sr.startOffset);
            liveRange.setEnd(sr.endContainer, sr.endOffset);
            const isCollapsed = liveRange.collapsed;
            const isBackward = docSel.direction === 'backward';
            const anchorInHost = isNodeInHost(host, docSel.anchorNode);
            const focusInHost = isNodeInHost(host, docSel.focusNode);
            const anchorNode = anchorInHost
              ? docSel.anchorNode
              : isBackward
                ? liveRange.endContainer
                : liveRange.startContainer;
            const anchorOffset = anchorInHost
              ? docSel.anchorOffset
              : isBackward
                ? liveRange.endOffset
                : liveRange.startOffset;
            const focusNode = focusInHost
              ? docSel.focusNode
              : isBackward
                ? liveRange.startContainer
                : liveRange.endContainer;
            const focusOffset = focusInHost
              ? docSel.focusOffset
              : isBackward
                ? liveRange.startOffset
                : liveRange.endOffset;
            return {
              sel: docSel,
              range: liveRange,
              isCollapsed,
              focusNode,
              focusOffset,
              anchorNode,
              anchorOffset,
            };
          } catch {
            return null;
          }
        }
      }
    }
  }

  return null;
}

function rangesHaveSameBounds(a: Range, b: Range): boolean {
  return (
    a.startContainer === b.startContainer &&
    a.startOffset === b.startOffset &&
    a.endContainer === b.endContainer &&
    a.endOffset === b.endOffset
  );
}

function selectionAppliedToHost(
  sel: Selection,
  host: HTMLElement,
  shadowRoots: ShadowRoot[],
  allowRetargetedAncestor = false
): boolean {
  if (sel.rangeCount === 0) {
    return false;
  }
  const cur = sel.getRangeAt(0);
  if (isNodeInHost(host, cur.startContainer) && isNodeInHost(host, cur.endContainer)) {
    return true;
  }
  const selWithComposed = sel as SelectionWithComposed;
  if (shadowRoots.length > 0 && typeof selWithComposed.getComposedRanges === 'function') {
    const composed = callGetComposedRanges(selWithComposed, shadowRoots);
    if (
      composed &&
      composed.length > 0 &&
      isNodeInHost(host, composed[0].startContainer) &&
      isNodeInHost(host, composed[0].endContainer)
    ) {
      return true;
    }
  }
  if (allowRetargetedAncestor && shadowRoots.length > 0) {
    return shadowRoots.some(
      (sr) => cur.startContainer === sr.host || sr.host.contains(cur.startContainer)
    );
  }
  return false;
}

export function applyRangeToSelection(host: HTMLElement, range: Range): boolean {
  const doc = host.ownerDocument;
  if (!doc) {
    return false;
  }
  const root = host.getRootNode?.();
  const docSel = getDocumentSelection(doc);
  if (!isShadowRootNode(root)) {
    if (!docSel) {
      return false;
    }
    try {
      docSel.removeAllRanges();
      docSel.addRange(range);
      if (docSel.rangeCount > 0) {
        const cur = docSel.getRangeAt(0);
        if (isNodeInHost(host, cur.startContainer) && isNodeInHost(host, cur.endContainer)) {
          return true;
        }
      }
    } catch {
      // Fall back to setBaseAndExtent below
    }
    if (typeof docSel.setBaseAndExtent === 'function') {
      try {
        docSel.setBaseAndExtent(
          range.startContainer,
          range.startOffset,
          range.endContainer,
          range.endOffset
        );
        return docSel.rangeCount > 0;
      } catch {
        return false;
      }
    }
    return false;
  }

  const primarySel = getSelectionForNode(host);
  const shadowRoots = collectAncestorShadowRoots(host);
  const candidates: Selection[] = [];
  if (primarySel) {
    candidates.push(primarySel);
  }
  if (docSel && docSel !== primarySel) {
    candidates.push(docSel);
  }

  for (let i = 0; i < candidates.length; i++) {
    const sel = candidates[i];
    const isLastCandidate = i === candidates.length - 1;
    const canTryBaseAndExtent = typeof sel.setBaseAndExtent === 'function';
    try {
      sel.removeAllRanges();
      sel.addRange(range);
      if (
        selectionAppliedToHost(
          sel,
          host,
          shadowRoots,
          isLastCandidate && sel === docSel && !canTryBaseAndExtent
        )
      ) {
        return true;
      }
    } catch {
      // Fall back to setBaseAndExtent or next Selection object
    }
    if (canTryBaseAndExtent) {
      try {
        sel.setBaseAndExtent(
          range.startContainer,
          range.startOffset,
          range.endContainer,
          range.endOffset
        );
        if (
          selectionAppliedToHost(
            sel,
            host,
            shadowRoots,
            isLastCandidate && sel === docSel
          )
        ) {
          return true;
        }
      } catch {
        // Try next Selection candidate
      }
    }
  }
  return false;
}

function getSelectionInHost(
  host: HTMLElement
): { anchorNode: Node; anchorOffset: number } | null {
  const selInfo = getSelectionRangeForHost(host);
  if (!selInfo) return null;
  return {
    anchorNode: selInfo.range.startContainer,
    anchorOffset: selInfo.range.startOffset,
  };
}

function selectionRangeMatchesAsyncSnapshot(
  range: Range,
  snapshot: AsyncSelectionSnapshot | undefined
): boolean {
  if (!snapshot) return false;
  return (
    range.startContainer === snapshot.startContainer &&
    range.startOffset === snapshot.startOffset &&
    range.endContainer === snapshot.endContainer &&
    range.endOffset === snapshot.endOffset
  );
}

interface InputProbeState {
  beforeInputFired: boolean;
  beforeInputPrevented: boolean;
  inputFired: boolean;
  reset(): void;
}

function runWithInputProbe<T>(
  host: HTMLElement,
  doc: Document,
  fn: (probe: InputProbeState) => T
): T {
  const probe: InputProbeState = {
    beforeInputFired: false,
    beforeInputPrevented: false,
    inputFired: false,
    reset() {
      this.beforeInputFired = false;
      this.beforeInputPrevented = false;
      this.inputFired = false;
    },
  };
  const isEventFromHost = (ev: Event): boolean => {
    if (typeof ev.composedPath === 'function') {
      return ev.composedPath().includes(host);
    }
    return true;
  };
  const onBeforeInputCapture = (ev: Event): void => {
    probe.beforeInputFired = true;
    if (ev.defaultPrevented) {
      probe.beforeInputPrevented = true;
    }
  };
  const onBeforeInputBubble = (ev: Event): void => {
    if (ev.defaultPrevented) {
      probe.beforeInputPrevented = true;
    }
  };
  const onAncestorBeforeInputBubble = (ev: Event): void => {
    if (!isEventFromHost(ev)) return;
    if (ev.defaultPrevented) {
      probe.beforeInputPrevented = true;
    }
  };
  const onInput = (): void => {
    probe.inputFired = true;
  };
  const onAncestorInput = (ev: Event): void => {
    if (!isEventFromHost(ev)) return;
    probe.inputFired = true;
  };
  const shadowRoots = collectAncestorShadowRoots(host);
  const bubbleTarget: EventTarget = doc.defaultView ?? doc;
  host.addEventListener('beforeinput', onBeforeInputCapture, true);
  host.addEventListener('beforeinput', onBeforeInputBubble, false);
  host.addEventListener('input', onInput, true);
  host.addEventListener('input', onInput, false);
  bubbleTarget.addEventListener('beforeinput', onAncestorBeforeInputBubble, false);
  bubbleTarget.addEventListener('input', onAncestorInput, false);
  for (const sr of shadowRoots) {
    sr.addEventListener('beforeinput', onAncestorBeforeInputBubble, false);
    sr.addEventListener('input', onAncestorInput, false);
  }
  try {
    return fn(probe);
  } finally {
    host.removeEventListener('beforeinput', onBeforeInputCapture, true);
    host.removeEventListener('beforeinput', onBeforeInputBubble, false);
    host.removeEventListener('input', onInput, true);
    host.removeEventListener('input', onInput, false);
    bubbleTarget.removeEventListener('beforeinput', onAncestorBeforeInputBubble, false);
    bubbleTarget.removeEventListener('input', onAncestorInput, false);
    for (const sr of shadowRoots) {
      sr.removeEventListener('beforeinput', onAncestorBeforeInputBubble, false);
      sr.removeEventListener('input', onAncestorInput, false);
    }
  }
}

function dispatchCancelableBeforeInput(
  host: HTMLElement,
  doc: Document,
  range: Range,
  replacement: string,
  isPureDelete: boolean
): { supported: boolean; canceled: boolean } {
  const win = doc.defaultView;
  const InputEventCtor =
    win?.InputEvent ?? (typeof InputEvent === 'function' ? InputEvent : undefined);
  if (typeof InputEventCtor !== 'function') {
    return { supported: false, canceled: false };
  }
  const StaticRangeCtor =
    win?.StaticRange ?? (typeof StaticRange === 'function' ? StaticRange : undefined);
  let targetRanges: StaticRange[] | undefined;
  if (typeof StaticRangeCtor === 'function') {
    try {
      targetRanges = [new StaticRangeCtor(range)];
    } catch {
      targetRanges = undefined;
    }
  }
  const rawTarget =
    range.startContainer.nodeType === 1
      ? range.startContainer
      : range.startContainer.parentElement ?? host;
  const eventTarget =
    rawTarget === host || host.contains(rawTarget) ? rawTarget : host;
  const init: InputEventInit = {
    inputType: isPureDelete ? 'deleteContentBackward' : 'insertText',
    ...(isPureDelete ? {} : { data: replacement }),
    bubbles: true,
    cancelable: true,
    composed: true,
    ...(targetRanges ? { targetRanges } : {}),
  };
  let biEvent: InputEvent;
  try {
    biEvent = new InputEventCtor('beforeinput', init);
  } catch {
    const { targetRanges: _ignored, ...fallbackInit } = init;
    biEvent = new InputEventCtor('beforeinput', fallbackInit);
  }
  const notCanceled = eventTarget.dispatchEvent(biEvent);
  return {
    supported: true,
    canceled: !notCanceled || biEvent.defaultPrevented,
  };
}

interface ContentEditableDispatchOutcome {
  applied: boolean;
  asyncFrameworkPending: boolean;
  synchronousMismatch: boolean;
  frameworkPendingMicrotask: boolean;
  liveBlock: HTMLElement;
}

function runBeforeInputAndExecCommandSteps(
  host: HTMLElement,
  doc: Document,
  range: Range,
  replacement: string,
  expectedText: string,
  initialLiveBlock: HTMLElement,
  isPureDelete: boolean,
  requireDomChangeForExpected: boolean,
  measureDomResult: () => {
    postBlock: HTMLElement;
    afterText: string;
    domUnchanged: boolean;
  }
): ContentEditableDispatchOutcome {
  const outcome: ContentEditableDispatchOutcome = {
    applied: false,
    asyncFrameworkPending: false,
    synchronousMismatch: false,
    frameworkPendingMicrotask: false,
    liveBlock: initialLiveBlock,
  };
  try {
    runWithInputProbe(host, doc, (probe) => {
      let step1DomUnchanged = true;
      const bi = dispatchCancelableBeforeInput(host, doc, range, replacement, isPureDelete);
      if (bi.supported) {
        if (bi.canceled) {
          probe.beforeInputPrevented = true;
        }
        const step1 = measureDomResult();
        outcome.liveBlock = step1.postBlock;
        step1DomUnchanged = step1.domUnchanged;
        const step1Matched =
          (!requireDomChangeForExpected || !step1.domUnchanged) &&
          step1.afterText === expectedText;
        if (step1Matched) {
          outcome.applied = true;
          outcome.asyncFrameworkPending = false;
        } else if (probe.beforeInputPrevented && step1.domUnchanged) {
          outcome.applied = true;
          outcome.asyncFrameworkPending = true;
        } else if (!step1.domUnchanged) {
          outcome.synchronousMismatch = true;
        }
        if (probe.beforeInputPrevented || probe.inputFired) {
          outcome.frameworkPendingMicrotask = true;
        }
      }

      if (
        !outcome.applied &&
        !outcome.synchronousMismatch &&
        !probe.beforeInputPrevented &&
        step1DomUnchanged &&
        typeof doc.execCommand === 'function'
      ) {
        probe.reset();
        const ok = isPureDelete
          ? doc.execCommand('delete', false)
          : doc.execCommand('insertText', false, replacement);
        const step2 = measureDomResult();
        outcome.liveBlock = step2.postBlock;
        const claimedByHost =
          probe.beforeInputPrevented ||
          (probe.beforeInputFired && !ok) ||
          (probe.inputFired && step2.domUnchanged);
        outcome.synchronousMismatch =
          !step2.domUnchanged && step2.afterText !== expectedText;
        const deferredAsyncClaim = claimedByHost && step2.domUnchanged;
        if (probe.beforeInputPrevented || probe.inputFired || deferredAsyncClaim) {
          outcome.frameworkPendingMicrotask = true;
        }
        const step2Matched =
          (!requireDomChangeForExpected || !step2.domUnchanged) &&
          step2.afterText === expectedText;
        if (step2Matched || deferredAsyncClaim) {
          outcome.applied = true;
          outcome.asyncFrameworkPending = deferredAsyncClaim;
        }
      }
    });
  } catch {
    outcome.applied = false;
  }
  return outcome;
}

function resolveTargetBlockAnchor(
  host: HTMLElement,
  targetBlock: HTMLElement
): { localAnchor: Node | null; localOffset: number } {
  const selPos = getSelectionInHost(host);
  if (!selPos) {
    return { localAnchor: null, localOffset: 0 };
  }
  const resolved = resolveBlockAndAnchor(host, selPos.anchorNode, selPos.anchorOffset);
  if (resolved.block === targetBlock) {
    return { localAnchor: resolved.localAnchor, localOffset: resolved.localOffset };
  }
  return { localAnchor: null, localOffset: 0 };
}

function resolveHostChildTargetBlock(
  host: HTMLElement,
  targetBlock: HTMLElement | null | undefined,
  selResolvedBlock: HTMLElement | null,
  waitedAsyncGen: number | undefined,
  start: number,
  end: number
): HTMLElement | null | undefined {
  if (
    targetBlock !== host ||
    collectContentUnitsWithCaret(host, null, 0, false, host).text !== ''
  ) {
    return targetBlock;
  }
  const selBlockText =
    selResolvedBlock && selResolvedBlock !== host
      ? collectContentUnitsWithCaret(selResolvedBlock, null, 0, false, host).text
      : '';
  const minExpectedLen = Math.max(start, end);
  if (
    waitedAsyncGen !== undefined &&
    minExpectedLen > 0 &&
    (!selResolvedBlock || selResolvedBlock === host || selBlockText === '')
  ) {
    let nonEmptyChild: HTMLElement | null = null;
    for (const child of Array.from(host.children)) {
      if (!isBlockElement(child) || shouldSkipSubtree(child) || child === selResolvedBlock) {
        continue;
      }
      const childText = collectContentUnitsWithCaret(child, null, 0, false, host).text;
      if (childText.length >= minExpectedLen && childText.length > 0) {
        return child;
      }
      if (!nonEmptyChild && childText.length > 0) {
        nonEmptyChild = child;
      }
    }
    if (nonEmptyChild) {
      return nonEmptyChild;
    }
  }
  return selResolvedBlock && selResolvedBlock !== host ? selResolvedBlock : targetBlock;
}

function resolveBlockContext(
  host: HTMLElement,
  targetBlock?: HTMLElement | null
): ResolvedBlockAnchor {
  if (
    targetBlock &&
    targetBlock.isConnected &&
    (targetBlock === host || host.contains(targetBlock))
  ) {
    const { localAnchor, localOffset } = resolveTargetBlockAnchor(host, targetBlock);
    return { block: targetBlock, localAnchor, localOffset };
  }
  const selPos = getSelectionInHost(host);
  return resolveBlockAndAnchor(host, selPos?.anchorNode ?? null, selPos?.anchorOffset);
}

function getActiveBlockContainer(
  host: HTMLElement,
  anchorNode: Node | null,
  anchorOffset?: number
): HTMLElement {
  return resolveBlockAndAnchor(host, anchorNode, anchorOffset).block;
}

function collectContentUnitsWithCaret(
  block: HTMLElement,
  localAnchor: Node | null,
  localOffset: number,
  includeTrailingBr = false,
  hostElement?: HTMLElement
): UnitsAndCaret {
  const units: ContentUnit[] = [];
  let rawText = '';
  let totalLen = 0;
  let caretOffset: number | null = null;
  let lastBrUnitIndex = -1;
  let caretLenAtLastBrEnd = -1;

  const isHostRunIsolation = Boolean(hostElement && block === hostElement);
  let childStart = 0;
  let childEnd = block.childNodes.length;

  if (isHostRunIsolation && block.childNodes.length > 0) {
    let activeTopIdx = -1;
    if (localAnchor) {
      if (localAnchor === block) {
        if (
          localOffset < block.childNodes.length &&
          !isBlockElement(block.childNodes[localOffset])
        ) {
          activeTopIdx = localOffset;
        } else if (
          localOffset > 0 &&
          !isBlockElement(block.childNodes[localOffset - 1])
        ) {
          activeTopIdx = localOffset - 1;
        }
      } else {
        let top: Node | null = localAnchor;
        while (top && top.parentNode !== block) {
          top = top.parentNode;
        }
        if (top) {
          activeTopIdx = getNodeIndex(top);
        }
      }
    }

    if (activeTopIdx >= 0) {
      childStart = activeTopIdx;
      while (childStart > 0 && !isBlockElement(block.childNodes[childStart - 1])) {
        childStart--;
      }
      childEnd = activeTopIdx + 1;
      while (childEnd < block.childNodes.length && !isBlockElement(block.childNodes[childEnd])) {
        childEnd++;
      }
    } else if (localAnchor === null) {
      const hasDirectInline = Array.from(block.childNodes).some(
        (c) =>
          !isBlockElement(c) &&
          (c.nodeType === 1 || (c.nodeType === 3 && (c as Text).length > 0))
      );
      if (hasDirectInline) {
        while (childStart < childEnd && isBlockElement(block.childNodes[childStart])) {
          childStart++;
        }
        let scan = childStart;
        while (scan < childEnd && !isBlockElement(block.childNodes[scan])) {
          scan++;
        }
        childEnd = scan;
      }
    }
  }

  const visit = (node: Node): void => {
    if (node.nodeType === 3) {
      const tn = node as Text;
      if (node === localAnchor && caretOffset === null) {
        caretOffset = totalLen + Math.max(0, Math.min(localOffset, tn.length));
      }
      units.push({ kind: 'text', node: tn, length: tn.length });
      rawText += tn.data;
      totalLen += tn.length;
      return;
    }

    if (node !== block && shouldSkipSubtree(node)) {
      return;
    }
    if (isHostRunIsolation && node !== block && isBlockElement(node)) {
      return;
    }

    if (node.nodeType === 1 && (node as Element).tagName.toUpperCase() === 'BR') {
      const br = node as HTMLBRElement;
      if (node === localAnchor && caretOffset === null && localOffset <= 0) {
        caretOffset = totalLen;
      }
      units.push({ kind: 'br', node: br, length: 1 });
      rawText += '\n';
      totalLen += 1;
      lastBrUnitIndex = units.length - 1;
      caretLenAtLastBrEnd = totalLen;
      if (node === localAnchor && caretOffset === null && localOffset > 0) {
        caretOffset = totalLen;
      }
      return;
    }

    const children = node.childNodes;
    const isTargetParent = node === localAnchor && caretOffset === null;
    const clampedTargetOffset = isTargetParent
      ? Math.max(0, Math.min(localOffset, children.length))
      : -1;

    for (let i = 0; i < children.length; i++) {
      if (isTargetParent && i === clampedTargetOffset && caretOffset === null) {
        caretOffset = totalLen;
      }
      visit(children[i]);
    }
    if (isTargetParent && clampedTargetOffset === children.length && caretOffset === null) {
      caretOffset = totalLen;
    }
  };

  const isBlockTarget = block === localAnchor && caretOffset === null;
  const clampedBlockOffset = isBlockTarget
    ? Math.max(0, Math.min(localOffset, block.childNodes.length))
    : -1;

  for (let i = childStart; i < childEnd; i++) {
    if (isBlockTarget && i === clampedBlockOffset && caretOffset === null) {
      caretOffset = totalLen;
    }
    visit(block.childNodes[i]);
  }
  if (isBlockTarget && clampedBlockOffset >= childEnd && caretOffset === null) {
    caretOffset = totalLen;
  }

  if (!includeTrailingBr && lastBrUnitIndex >= 0) {
    let onlyEmptyTextAfter = true;
    for (let i = lastBrUnitIndex + 1; i < units.length; i++) {
      const u = units[i];
      if (u.kind === 'br' || (u.kind === 'text' && u.length > 0)) {
        onlyEmptyTextAfter = false;
        break;
      }
    }
    if (onlyEmptyTextAfter) {
      const hasAnyText = units.some((u) => u.kind === 'text' && u.length > 0);
      const hasEarlierBr = units.some((u, idx) => idx < lastBrUnitIndex && u.kind === 'br');
      const isLoneEmptyBlockBr = !hasAnyText && !hasEarlierBr;
      const caretExplicitlyAfterBr =
        caretOffset !== null && caretOffset >= caretLenAtLastBrEnd;
      if (!caretExplicitlyAfterBr || isLoneEmptyBlockBr) {
        units.splice(lastBrUnitIndex, 1);
        let trimmedRaw = '';
        for (const u of units) {
          trimmedRaw += u.kind === 'br' ? '\n' : u.node.data;
        }
        rawText = trimmedRaw;
        totalLen = rawText.length;
        if (caretOffset !== null && caretOffset > totalLen) {
          caretOffset = totalLen;
        }
      }
    }
  }

  return {
    units,
    text: normalizeNbsp(rawText),
    caretOffset: caretOffset ?? totalLen,
  };
}

function sumUnitLengths(units: ContentUnit[]): number {
  let total = 0;
  for (const u of units) {
    total += u.length;
  }
  return total;
}

function resolveOffsetPosition(
  units: ContentUnit[],
  container: HTMLElement,
  targetOffset: number,
  preferNextAtBoundary: boolean
): DomPosition {
  if (units.length === 0) {
    return { node: container, offset: 0 };
  }

  let totalLen = 0;
  let lastNonEmptyIdx = -1;
  for (let i = 0; i < units.length; i++) {
    totalLen += units[i].length;
    if (units[i].length > 0) {
      lastNonEmptyIdx = i;
    }
  }
  if (lastNonEmptyIdx === -1) {
    return {
      node: units[0].kind === 'text' ? units[0].node : container,
      offset: 0,
    };
  }

  const clamped = Math.max(0, Math.min(targetOffset, totalLen));
  let acc = 0;

  for (let i = 0; i < units.length; i++) {
    const u = units[i];
    const len = u.length;
    if (len === 0) {
      continue;
    }
    const isLast = i === lastNonEmptyIdx;

    if (u.kind === 'text') {
      if (preferNextAtBoundary) {
        if (clamped < acc + len || (isLast && clamped <= acc + len)) {
          return { node: u.node, offset: Math.max(0, clamped - acc) };
        }
      } else if (clamped <= acc + len) {
        return { node: u.node, offset: Math.max(0, clamped - acc) };
      }
    } else {
      const parent = u.node.parentNode ?? container;
      const brIdx = getNodeIndex(u.node);
      if (clamped === acc) {
        if (preferNextAtBoundary || isLast || acc === 0) {
          return { node: parent, offset: brIdx };
        }
      }
      if (preferNextAtBoundary) {
        if (clamped < acc + len) {
          return { node: parent, offset: brIdx };
        }
        if (isLast && clamped <= acc + len) {
          return { node: parent, offset: brIdx + 1 };
        }
      } else if (clamped <= acc + len) {
        return { node: parent, offset: clamped > acc ? brIdx + 1 : brIdx };
      }
    }
    acc += len;
  }

  const last = units[lastNonEmptyIdx];
  if (last.kind === 'text') {
    return { node: last.node, offset: last.length };
  }
  return {
    node: last.node.parentNode ?? container,
    offset: getNodeIndex(last.node) + 1,
  };
}

export function resolveContentEditableDomRange(
  el: HTMLElement,
  startOffset: number,
  endOffset: number,
  targetBlock?: HTMLElement | null
): Range | null {
  if (!isContentEditableElement(el)) {
    return null;
  }
  const doc = el.ownerDocument;
  if (!doc) {
    return null;
  }

  const host = getContentEditableHost(el) ?? el;
  const { block, localAnchor, localOffset } = resolveBlockContext(host, targetBlock);

  const { units } = collectContentUnitsWithCaret(
    block,
    localAnchor,
    localOffset,
    false,
    host
  );
  const totalLen = sumUnitLengths(units);
  if (totalLen === 0) {
    return null;
  }

  const start = Math.max(0, Math.min(startOffset, totalLen));
  const end = Math.max(start, Math.min(endOffset, totalLen));
  if (end <= start) {
    return null;
  }

  const startPos = resolveOffsetPosition(units, block, start, true);
  const endPos = resolveOffsetPosition(units, block, end, false);
  const domRange = doc.createRange();
  domRange.setStart(startPos.node, startPos.offset);
  domRange.setEnd(endPos.node, endPos.offset);
  return domRange;
}

function isInputOrTextarea(
  el: HTMLElement
): el is HTMLInputElement | HTMLTextAreaElement {
  const tag = el.tagName.toUpperCase();
  return tag === 'INPUT' || tag === 'TEXTAREA';
}

function dispatchSafeInputEvent(
  target: HTMLElement,
  data: string,
  inputType: 'insertText' | 'deleteContentBackward' = 'insertText'
): void {
  const win = target.ownerDocument?.defaultView;
  const InputEventCtor = win?.InputEvent ?? (typeof InputEvent !== 'undefined' ? InputEvent : undefined);
  if (typeof InputEventCtor === 'function') {
    try {
      target.dispatchEvent(
        new InputEventCtor('input', {
          bubbles: true,
          cancelable: false,
          composed: true,
          inputType,
          ...(inputType === 'deleteContentBackward' ? {} : { data }),
        })
      );
      return;
    } catch {
      // Fallback to generic Event below
    }
  }
  target.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
}

const HIGHLIGHT_STYLE_CSS = `::highlight(${UNCERTAIN_HIGHLIGHT_NAME}) {
  text-decoration: underline dotted rgba(99, 102, 241, 0.8);
  text-underline-offset: 3px;
  background-color: rgba(99, 102, 241, 0.08);
}`;
const injectedHighlightShadowRoots = new WeakSet<ShadowRoot>();

function ensureHighlightStyleInjected(
  doc: Document,
  target?: Node,
  trackedStyles?: Set<HTMLStyleElement>
): void {
  if (trackedStyles) {
    for (const tracked of trackedStyles) {
      if (!tracked.isConnected) {
        trackedStyles.delete(tracked);
      }
    }
  }
  if (!doc.getElementById(HIGHLIGHT_STYLE_ID)) {
    const styleEl = doc.createElement('style');
    styleEl.id = HIGHLIGHT_STYLE_ID;
    styleEl.textContent = HIGHLIGHT_STYLE_CSS;
    (doc.head ?? doc.documentElement)?.appendChild(styleEl);
    trackedStyles?.add(styleEl);
  }
  const root = target?.getRootNode?.();
  if (isShadowRootNode(root)) {
    const existing = root.getElementById?.(HIGHLIGHT_STYLE_ID) ?? null;
    if (existing) {
      injectedHighlightShadowRoots.add(root);
    } else if (!injectedHighlightShadowRoots.has(root)) {
      const shadowStyleEl = doc.createElement('style');
      shadowStyleEl.id = HIGHLIGHT_STYLE_ID;
      shadowStyleEl.textContent = HIGHLIGHT_STYLE_CSS;
      root.appendChild(shadowStyleEl);
      injectedHighlightShadowRoots.add(root);
      trackedStyles?.add(shadowStyleEl);
    }
  }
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
    if (isGoogleDocsInputElement(el)) {
      return true;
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
    if (isGoogleDocsInputElement(el)) {
      return true;
    }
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

  static getHostElement(el: HTMLElement): HTMLElement {
    if (isGoogleDocsInputElement(el)) {
      return (el.closest?.('[contenteditable="true"]') as HTMLElement | null) ?? el;
    }
    if (isInputOrTextarea(el)) {
      return el;
    }
    return getContentEditableHost(el) ?? el;
  }

  static getActiveBlock(el: HTMLElement): HTMLElement | null {
    if (isGoogleDocsInputElement(el)) {
      return null;
    }
    if (isInputOrTextarea(el) || !isContentEditableElement(el)) {
      return null;
    }
    const host = getContentEditableHost(el) ?? el;
    const selInfo = getSelectionRangeForHost(host);
    if (selInfo) {
      const { range, isCollapsed, focusNode, focusOffset } = selInfo;
      const pending = EditorAdapter.getPendingAsyncFlush(host);
      if (
        pending?.selectionCleared &&
        selectionRangeMatchesAsyncSnapshot(range, pending.asyncSelectionRange)
      ) {
        return pending.block.isConnected ? pending.block : host;
      }
      const useFocus =
        !isCollapsed &&
        focusNode &&
        (focusNode === host || host.contains(focusNode));
      const anchorNode = useFocus ? focusNode! : range.startContainer;
      const anchorOffset = useFocus ? focusOffset : range.startOffset;
      return getActiveBlockContainer(host, anchorNode, anchorOffset);
    }
    return getActiveBlockContainer(host, el, 0);
  }

  static getSelectionInfo(el: HTMLElement): SelectionRangeInfo | null {
    if (!EditorAdapter.isEditableElement(el) || isGoogleDocsInputElement(el)) {
      return null;
    }

    if (isInputOrTextarea(el)) {
      const value = el.value ?? '';
      const rawStart =
        typeof el.selectionStart === 'number' ? el.selectionStart : value.length;
      const rawEnd =
        typeof el.selectionEnd === 'number' ? el.selectionEnd : rawStart;
      const start = Math.min(rawStart, rawEnd);
      const end = Math.max(rawStart, rawEnd);
      return {
        kind: 'input',
        host: el,
        isCollapsed: start === end,
        start,
        end,
        text: value,
      };
    }

    const host = getContentEditableHost(el) ?? el;
    const selInfo = getSelectionRangeForHost(host, { requireEndInHost: true });
    if (!selInfo) {
      return null;
    }
    const { range } = selInfo;

    const pending = EditorAdapter.getPendingAsyncFlush(host);
    if (
      pending?.selectionCleared &&
      selectionRangeMatchesAsyncSnapshot(range, pending.asyncSelectionRange)
    ) {
      const livePendingBlock = pending.block.isConnected ? pending.block : host;
      return {
        kind: 'contenteditable',
        host,
        isCollapsed: true,
        multiBlock: false,
        block: livePendingBlock,
        endBlock: livePendingBlock,
        start: pending.latestExpectedCaret,
        end: pending.latestExpectedCaret,
        endInEndBlock: pending.latestExpectedCaret,
        text: pending.latestExpectedText,
        domRange: range,
      };
    }

    const startResolved = resolveBlockAndAnchor(
      host,
      range.startContainer,
      range.startOffset
    );
    const endResolved = resolveBlockAndAnchor(
      host,
      range.endContainer,
      range.endOffset
    );
    const startCollected = collectContentUnitsWithCaret(
      startResolved.block,
      startResolved.localAnchor,
      startResolved.localOffset,
      false,
      host
    );

    if (startResolved.block === endResolved.block) {
      const endCollected = collectContentUnitsWithCaret(
        endResolved.block,
        endResolved.localAnchor,
        endResolved.localOffset,
        false,
        host
      );
      const start = Math.min(startCollected.caretOffset, endCollected.caretOffset);
      const end = Math.max(startCollected.caretOffset, endCollected.caretOffset);
      return {
        kind: 'contenteditable',
        host,
        isCollapsed: range.collapsed || start === end,
        multiBlock: false,
        block: startResolved.block,
        endBlock: endResolved.block,
        start,
        end,
        endInEndBlock: end,
        text: startCollected.text,
        domRange: range,
      };
    }

    const endCollected = collectContentUnitsWithCaret(
      endResolved.block,
      endResolved.localAnchor,
      endResolved.localOffset,
      false,
      host
    );
    return {
      kind: 'contenteditable',
      host,
      isCollapsed: range.collapsed,
      multiBlock: true,
      block: startResolved.block,
      endBlock: endResolved.block,
      start: startCollected.caretOffset,
      end: startCollected.text.length,
      endInEndBlock: endCollected.caretOffset,
      text: startCollected.text,
      domRange: range,
    };
  }

  static hasSelection(el: HTMLElement): boolean {
    const info = EditorAdapter.getSelectionInfo(el);
    return Boolean(info && !info.isCollapsed);
  }

  static clearAsyncSelectionTracking(el: HTMLElement): void {
    if (isGoogleDocsInputElement(el)) return;
    const host = isInputOrTextarea(el) ? el : getContentEditableHost(el) ?? el;
    const pending = hostExpectedAsyncText.get(host);
    if (pending) {
      pending.selectionCleared = false;
      pending.asyncSelectionRange = undefined;
    }
  }

  static getBlockText(el: HTMLElement, targetBlock?: HTMLElement | null): string | null {
    if (!EditorAdapter.isEditableElement(el)) {
      return null;
    }
    if (isGoogleDocsInputElement(el)) {
      return googleDocsAdapter.getBlockText(el);
    }
    if (isInputOrTextarea(el)) {
      return el.value ?? '';
    }
    const host = getContentEditableHost(el) ?? el;
    const block =
      targetBlock &&
      targetBlock.isConnected &&
      (targetBlock === host || host.contains(targetBlock))
        ? targetBlock
        : EditorAdapter.getActiveBlock(el) ?? host;
    const { localAnchor, localOffset } = resolveTargetBlockAnchor(host, block);
    const collected = collectContentUnitsWithCaret(
      block,
      localAnchor,
      localOffset,
      false,
      host
    );
    return collected.text;
  }

  static getTextAndCaret(el: HTMLElement): TextAndCaret | null {
    if (!EditorAdapter.isEditableElement(el)) {
      return null;
    }

    if (isGoogleDocsInputElement(el)) {
      return googleDocsAdapter.getTextAndCaret(el);
    }

    if (isInputOrTextarea(el)) {
      const value = el.value ?? '';
      const caretOffset =
        typeof el.selectionStart === 'number' ? el.selectionStart : value.length;
      return { text: value, caretOffset };
    }

    const doc = el.ownerDocument;
    const host = getContentEditableHost(el) ?? el;
    const selInfo = getSelectionRangeForHost(host);

    if (selInfo) {
      const { range, isCollapsed, focusNode, focusOffset } = selInfo;
      const useFocus =
        !isCollapsed &&
        focusNode &&
        (focusNode === host || host.contains(focusNode));
      const anchorNode = useFocus ? focusNode! : range.startContainer;
      const anchorOffset = useFocus ? focusOffset : range.startOffset;
      const resolved = resolveBlockAndAnchor(host, anchorNode, anchorOffset);
      const collected = collectContentUnitsWithCaret(
        resolved.block,
        resolved.localAnchor,
        resolved.localOffset,
        false,
        host
      );
      return { text: collected.text, caretOffset: collected.caretOffset };
    }

    const deepActive = getDeepActiveElement(doc);
    if (deepActive === host || host.contains(deepActive)) {
      const resolved = resolveBlockAndAnchor(host, deepActive ?? host, 0);
      const collected = collectContentUnitsWithCaret(
        resolved.block,
        null,
        0,
        false,
        host
      );
      return { text: collected.text, caretOffset: collected.text.length };
    }

    return null;
  }

  static isAsyncFlushPending(el: HTMLElement): boolean {
    if (isGoogleDocsInputElement(el)) return false;
    const host = isInputOrTextarea(el) ? el : getContentEditableHost(el) ?? el;
    const pendingGen = hostAsyncFlushPending.get(host);
    return pendingGen !== undefined && pendingGen === hostEditGen.get(host);
  }

  static getPendingAsyncFlush(el: HTMLElement): PendingAsyncFlushInfo | null {
    if (!EditorAdapter.isAsyncFlushPending(el)) return null;
    const host = isInputOrTextarea(el) ? el : getContentEditableHost(el) ?? el;
    return hostExpectedAsyncText.get(host) ?? null;
  }

  static isFrameworkMicrotaskPending(el: HTMLElement): boolean {
    if (isGoogleDocsInputElement(el)) return false;
    const host = isInputOrTextarea(el) ? el : getContentEditableHost(el) ?? el;
    return hostFrameworkMicrotaskPending.has(host);
  }

  static restorePendingOutsideSelection(el: HTMLElement, ev?: KeyboardEvent): void {
    if (ev && isBareModifierKey(ev)) return;
    if (isGoogleDocsInputElement(el)) return;
    const host = isInputOrTextarea(el) ? el : getContentEditableHost(el) ?? el;
    const restoreFn = hostPendingOutsideRestore.get(host);
    if (restoreFn) {
      restoreFn(ev);
    }
  }

  static deleteSelection(
    el: HTMLElement,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void,
    preReadSelInfo?: SelectionRangeInfo | null
  ): boolean {
    const info = preReadSelInfo ?? EditorAdapter.getSelectionInfo(el);
    if (!info || info.isCollapsed) {
      return true;
    }
    return EditorAdapter.replaceSelection(
      el,
      '',
      info.start,
      onAsyncFlushSettled,
      info
    );
  }

  static replaceSelection(
    el: HTMLElement,
    replacement: string,
    newCaretOffset?: number,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void,
    preReadSelInfo?: SelectionRangeInfo | null
  ): boolean {
    if (isGoogleDocsInputElement(el)) {
      const caretNow = googleDocsAdapter.getTextAndCaret(el).caretOffset;
      return googleDocsAdapter.replaceRange(
        el,
        caretNow,
        caretNow,
        replacement,
        newCaretOffset
      );
    }
    const info = preReadSelInfo ?? EditorAdapter.getSelectionInfo(el);
    if (!info) {
      return false;
    }
    if (info.kind === 'input') {
      return EditorAdapter.replaceRangeInternal(
        el,
        info.start,
        info.end,
        replacement,
        newCaretOffset,
        undefined,
        onAsyncFlushSettled
      );
    }
    if (!info.multiBlock) {
      return EditorAdapter.replaceRangeInternal(
        el,
        info.start,
        info.end,
        replacement,
        newCaretOffset,
        info.block,
        onAsyncFlushSettled
      );
    }
    return EditorAdapter.replaceMultiBlockSelectionInternal(
      el,
      info,
      replacement,
      newCaretOffset,
      onAsyncFlushSettled
    );
  }

  private static replaceMultiBlockSelectionInternal(
    el: HTMLElement,
    selInfo: Extract<SelectionRangeInfo, { kind: 'contenteditable' }>,
    replacement: string,
    newCaretOffset?: number,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void
  ): boolean {
    const doc = el.ownerDocument;
    if (!doc) return false;
    if (
      el.getAttribute('aria-disabled') === 'true' ||
      el.getAttribute('aria-readonly') === 'true'
    ) {
      return false;
    }

    const host = selInfo.host;
    const hasSelApi = Boolean(getSelectionForNode(host) ?? getDocumentSelection(doc));
    if (!hasSelApi) return false;

    const scheduledGen = bumpHostEditGen(host);
    const deepActiveInit = getDeepActiveElement(doc);
    if (deepActiveInit !== host && !host.contains(deepActiveInit)) {
      host.focus?.({ preventScroll: true });
    }

    const range = selInfo.domRange;
    const curSelInfo = getSelectionRangeForHost(host, { requireEndInHost: true });
    if (!curSelInfo || !rangesHaveSameBounds(curSelInfo.range, range)) {
      if (applyRangeToSelection(host, range)) {
        doc.dispatchEvent(new Event('selectionchange'));
      }
    }

    const startBlock = selInfo.block;
    const endBlock = selInfo.endBlock;
    const prefix = selInfo.text.slice(0, selInfo.start);
    const endBlockText = EditorAdapter.getBlockText(host, endBlock) ?? '';
    const suffix = endBlockText.slice(selInfo.endInEndBlock);
    const repl = normalizeNbsp(replacement);
    const expectedText = prefix + repl + suffix;
    const targetCaret =
      newCaretOffset !== undefined
        ? Math.max(0, Math.min(newCaretOffset, expectedText.length))
        : prefix.length + repl.length;
    const isPureDelete = repl === '';

    const beforeHostText = normalizeNbsp(host.textContent ?? '');
    const beforeStartBlockText = normalizeNbsp(selInfo.text);
    const startBlockIndex =
      startBlock.parentElement === host
        ? Array.prototype.indexOf.call(host.children, startBlock)
        : -1;

    const resolveMergedBlockAndText = (): {
      block: HTMLElement;
      text: string;
    } => {
      let postBlock: HTMLElement;
      if (startBlock.isConnected) {
        postBlock = startBlock;
      } else if (
        startBlockIndex >= 0 &&
        startBlockIndex < host.children.length &&
        isBlockElement(host.children[startBlockIndex])
      ) {
        postBlock = host.children[startBlockIndex] as HTMLElement;
      } else {
        postBlock = resolveBlockContext(host).block;
      }
      if (
        postBlock === host &&
        collectContentUnitsWithCaret(host, null, 0, false, host).text === ''
      ) {
        const childResolved = resolveBlockContext(host).block;
        if (childResolved && childResolved !== host && host.contains(childResolved)) {
          postBlock = childResolved;
        }
      }
      const collected = collectContentUnitsWithCaret(postBlock, null, 0, false, host).text;
      const text =
        collected === expectedText ||
        (expectedText.length > collected.length &&
          collectContentUnitsWithCaret(postBlock, null, 0, true, host).text === expectedText)
          ? expectedText
          : collected;
      return { block: postBlock, text };
    };

    const measureDomResult = (): {
      postBlock: HTMLElement;
      afterText: string;
      domUnchanged: boolean;
    } => {
      const curHostText = normalizeNbsp(host.textContent ?? '');
      const domUnchanged =
        curHostText === beforeHostText &&
        startBlock.isConnected &&
        endBlock.isConnected;
      if (domUnchanged) {
        return {
          postBlock: startBlock,
          afterText: beforeStartBlockText,
          domUnchanged: true,
        };
      }
      const { block: postBlock, text: afterText } = resolveMergedBlockAndText();
      return { postBlock, afterText, domUnchanged: false };
    };

    const dispatchOutcome = runBeforeInputAndExecCommandSteps(
      host,
      doc,
      range,
      repl,
      expectedText,
      startBlock,
      isPureDelete,
      true,
      measureDomResult
    );
    const {
      applied,
      asyncFrameworkPending,
      synchronousMismatch,
      frameworkPendingMicrotask,
    } = dispatchOutcome;
    let liveBlock: HTMLElement = dispatchOutcome.liveBlock;

    const collapseCaretOnBlock = (targetEl: HTMLElement): void => {
      const collected = collectContentUnitsWithCaret(targetEl, null, 0, false, host);
      let updatedUnits = collected.units;
      if (expectedText.length > sumUnitLengths(updatedUnits)) {
        const withTrailing = collectContentUnitsWithCaret(targetEl, null, 0, true, host);
        if (sumUnitLengths(withTrailing.units) >= targetCaret) {
          updatedUnits = withTrailing.units;
        }
      }
      const caretPos = resolveOffsetPosition(updatedUnits, targetEl, targetCaret, false);
      const caretRange = doc.createRange();
      caretRange.setStart(caretPos.node, caretPos.offset);
      caretRange.collapse(true);
      if (applyRangeToSelection(host, caretRange)) {
        doc.dispatchEvent(new Event('selectionchange'));
      }
    };

    if (!applied && synchronousMismatch) {
      collapseCaretOnBlock(liveBlock.isConnected ? liveBlock : host);
      return false;
    }

    if (!applied) {
      const hostNodesBefore: Node[] = Array.from(host.childNodes);
      const getDirectChildInContainer = (
        node: Node | null,
        container: HTMLElement
      ): Node | null => {
        let cur: Node | null = node;
        while (cur && cur.parentNode !== container) {
          cur = cur.parentNode;
        }
        return cur && cur.parentNode === container ? cur : null;
      };
      const startTopNode =
        range.startContainer === host
          ? null
          : getDirectChildInContainer(range.startContainer, host);
      const startMinNodeIdx =
        range.startContainer === host
          ? range.startOffset
          : startTopNode
            ? hostNodesBefore.indexOf(startTopNode) + 1
            : hostNodesBefore.length;
      const endTopNode =
        endBlock !== host
          ? getDirectChildInContainer(endBlock, host)
          : range.endContainer === host
            ? null
            : getDirectChildInContainer(range.endContainer, host);
      const endStopNodeIdx =
        endBlock === host && range.endContainer === host
          ? range.endOffset
          : endTopNode
            ? hostNodesBefore.indexOf(endTopNode)
            : -1;

      const sharedBlockParent =
        startBlock !== host &&
        endBlock !== host &&
        startBlock.parentElement &&
        startBlock.parentElement === endBlock.parentElement &&
        startBlock.parentElement !== host
          ? startBlock.parentElement
          : null;
      const sharedChildrenBefore = sharedBlockParent
        ? Array.from(sharedBlockParent.children)
        : [];
      const sharedStartIdx = sharedBlockParent
        ? sharedChildrenBefore.indexOf(startBlock)
        : -1;
      const sharedEndIdx = sharedBlockParent
        ? sharedChildrenBefore.indexOf(endBlock)
        : -1;

      range.deleteContents();
      if (repl.length > 0) {
        const textNode = doc.createTextNode(repl);
        if (
          startBlock !== host &&
          startBlock.isConnected &&
          range.startContainer !== startBlock &&
          !startBlock.contains(range.startContainer)
        ) {
          startBlock.appendChild(textNode);
        } else {
          range.insertNode(textNode);
        }
      }

      if (startMinNodeIdx >= 0 && endStopNodeIdx > startMinNodeIdx) {
        for (let i = startMinNodeIdx; i < endStopNodeIdx; i++) {
          const mid = hostNodesBefore[i];
          if (
            mid &&
            mid.nodeType === 1 &&
            mid.parentNode === host &&
            mid !== startBlock &&
            mid !== endBlock &&
            !mid.contains(startBlock) &&
            !mid.contains(endBlock) &&
            (mid.textContent ?? '') === ''
          ) {
            (mid as Element).remove();
          }
        }
      }

      if (sharedBlockParent && sharedStartIdx >= 0 && sharedEndIdx > sharedStartIdx) {
        for (let i = sharedStartIdx + 1; i < sharedEndIdx; i++) {
          const mid = sharedChildrenBefore[i];
          if (
            mid &&
            mid.parentElement === sharedBlockParent &&
            mid !== startBlock &&
            mid !== endBlock &&
            (mid.textContent ?? '') === ''
          ) {
            mid.remove();
          }
        }
      }

      const removeEmptyWrappersUpTo = (
        startParent: HTMLElement | null,
        stopAncestor: HTMLElement
      ): void => {
        let wrapper = startParent;
        while (
          wrapper &&
          wrapper !== stopAncestor &&
          wrapper.isConnected &&
          wrapper.children.length === 0 &&
          (wrapper.textContent ?? '') === ''
        ) {
          const nextWrapper = wrapper.parentElement;
          wrapper.remove();
          wrapper = nextWrapper;
        }
      };

      if (
        startBlock !== host &&
        endBlock !== host &&
        startBlock !== endBlock &&
        startBlock.isConnected &&
        endBlock.isConnected &&
        !startBlock.contains(endBlock) &&
        !endBlock.contains(startBlock)
      ) {
        const endParent = endBlock.parentElement;
        while (endBlock.firstChild) {
          startBlock.appendChild(endBlock.firstChild);
        }
        endBlock.remove();
        removeEmptyWrappersUpTo(endParent, host);
      } else if (
        (startBlock === host || startBlock.contains(endBlock)) &&
        endBlock !== host &&
        endBlock.isConnected
      ) {
        const endParent = endBlock.parentElement;
        const insertRef = getDirectChildInContainer(endBlock, startBlock);
        if (insertRef && insertRef.parentNode === startBlock) {
          while (endBlock.firstChild) {
            startBlock.insertBefore(endBlock.firstChild, insertRef);
          }
          endBlock.remove();
          removeEmptyWrappersUpTo(endParent, startBlock);
        }
      }

      liveBlock = startBlock.isConnected ? startBlock : host;
      dispatchSafeInputEvent(
        host,
        repl,
        isPureDelete ? 'deleteContentBackward' : 'insertText'
      );
      collapseCaretOnBlock(liveBlock);
    } else if (!asyncFrameworkPending) {
      collapseCaretOnBlock(liveBlock.isConnected ? liveBlock : host);
    }

    if (asyncFrameworkPending) {
      hostAsyncFlushPending.set(host, scheduledGen);
      hostExpectedAsyncText.set(host, {
        block: liveBlock,
        endBlock,
        beforeText: beforeStartBlockText,
        beforeHostText,
        isMultiBlock: true,
        replaceStart: selInfo.start,
        replaceEnd: selInfo.start,
        expectedText,
        latestExpectedText: expectedText,
        latestExpectedCaret: targetCaret,
        selectionCleared: true,
        asyncSelectionRange: {
          startContainer: range.startContainer,
          startOffset: range.startOffset,
          endContainer: range.endContainer,
          endOffset: range.endOffset,
        },
      });
    }

    let microtaskToken: number | undefined;
    if (frameworkPendingMicrotask && typeof queueMicrotask === 'function') {
      microtaskToken = ++nextFrameworkMicrotaskToken;
      hostFrameworkMicrotaskPending.set(host, microtaskToken);
    }
    const clearFrameworkMicrotaskToken = (): void => {
      if (
        microtaskToken !== undefined &&
        hostFrameworkMicrotaskPending.get(host) === microtaskToken
      ) {
        hostFrameworkMicrotaskPending.delete(host);
      }
    };

    if (asyncFrameworkPending && typeof queueMicrotask === 'function') {
      const cleanupAsyncState = (): void => {
        if (hostAsyncFlushPending.get(host) === scheduledGen) {
          hostAsyncFlushPending.delete(host);
          hostExpectedAsyncText.delete(host);
        }
        doc.removeEventListener('pointerdown', onPointerDown, true);
        doc.removeEventListener('keydown', onKeyDown, true);
      };
      const onPointerDown = (): void => {
        if (hostEditGen.get(host) === scheduledGen) {
          bumpHostEditGen(host);
        }
        cleanupAsyncState();
      };
      const onKeyDown = (ev?: KeyboardEvent): void => {
        if (isBareModifierKey(ev) || ev?.defaultPrevented) return;
        if (hostEditGen.get(host) === scheduledGen) {
          bumpHostEditGen(host);
        }
        cleanupAsyncState();
      };
      doc.addEventListener('pointerdown', onPointerDown, true);
      doc.addEventListener('keydown', onKeyDown, true);

      const verifyAfterMultiBlockFlush = (): boolean => {
        if (hostEditGen.get(host) !== scheduledGen) return true;
        const deepActiveNow = getDeepActiveElement(doc);
        if (deepActiveNow !== host && !host.contains(deepActiveNow)) return true;
        const curHostText = normalizeNbsp(host.textContent ?? '');
        if (curHostText === beforeHostText && startBlock.isConnected && endBlock.isConnected) {
          return false;
        }
        const resolved = resolveMergedBlockAndText();
        if (resolved.text === expectedText) {
          if (hostAsyncFlushPending.get(host) === scheduledGen) {
            hostAsyncFlushPending.delete(host);
            hostExpectedAsyncText.delete(host);
          }
          collapseCaretOnBlock(resolved.block);
          onAsyncFlushSettled?.(resolved.block);
          return true;
        }
        return false;
      };

      queueMicrotask(() => {
        let rafScheduled = false;
        let verified = false;
        try {
          clearFrameworkMicrotaskToken();
          if (hostEditGen.get(host) !== scheduledGen) {
            verified = true;
            return;
          }
          verified = verifyAfterMultiBlockFlush();
          if (verified) return;
          const raf =
            doc.defaultView?.requestAnimationFrame?.bind(doc.defaultView) ??
            (typeof requestAnimationFrame === 'function' ? requestAnimationFrame : null);
          if (raf) {
            raf(() => {
              try {
                if (hostEditGen.get(host) === scheduledGen) {
                  verifyAfterMultiBlockFlush();
                }
              } finally {
                cleanupAsyncState();
              }
            });
            rafScheduled = true;
          }
        } finally {
          if (!rafScheduled) {
            cleanupAsyncState();
          }
        }
      });
    } else if (frameworkPendingMicrotask && typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        clearFrameworkMicrotaskToken();
        if (hostAsyncFlushPending.get(host) === scheduledGen) {
          hostAsyncFlushPending.delete(host);
          hostExpectedAsyncText.delete(host);
        }
      });
    }

    return true;
  }

  static replaceRange(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number,
    targetBlock?: HTMLElement | null,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void
  ): boolean {
    if (isGoogleDocsInputElement(el)) {
      return googleDocsAdapter.replaceRange(
        el,
        start,
        end,
        replacement,
        newCaretOffset
      );
    }
    return EditorAdapter.replaceRangeInternal(
      el,
      start,
      end,
      replacement,
      newCaretOffset,
      targetBlock,
      onAsyncFlushSettled
    );
  }

  private static replaceRangeInternal(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number,
    targetBlock?: HTMLElement | null,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void,
    allowMisplacedRecovery = true,
    waitedAsyncGen?: number,
    remainingQueueDefers = 8,
    sameGenDefers = 0,
    queuedTargetMeta?: { targetBlockIndex: number; caretInTarget: boolean }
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

      const scheduledInputGen = bumpHostEditGen(el);
      if (getDeepActiveElement(doc) !== el) {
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

      const isPureDeleteInput = diffReplacement === '' && diffStart < diffEnd;
      let applied = false;
      if (typeof doc.execCommand === 'function') {
        try {
          isPureDeleteInput
            ? doc.execCommand('delete', false)
            : doc.execCommand('insertText', false, diffReplacement);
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
        dispatchSafeInputEvent(
          el,
          diffReplacement,
          isPureDeleteInput ? 'deleteContentBackward' : 'insertText'
        );
      }

      const isOutOfBandInputEdit = targetCaret !== diffStart + diffReplacement.length;
      if (el.selectionStart !== targetCaret || el.selectionEnd !== targetCaret) {
        el.setSelectionRange?.(targetCaret, targetCaret);
      }
      if (isOutOfBandInputEdit && typeof queueMicrotask === 'function') {
        queueMicrotask(() => {
          if (
            hostEditGen.get(el) === scheduledInputGen &&
            getDeepActiveElement(doc) === el &&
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
    const preQueueSelPos = getSelectionInHost(host);
    const preQueueResolvedBlock = preQueueSelPos
      ? resolveBlockAndAnchor(host, preQueueSelPos.anchorNode, preQueueSelPos.anchorOffset).block
      : null;

    if (targetBlock !== undefined && targetBlock !== null) {
      if (!targetBlock.isConnected) {
        if (waitedAsyncGen !== undefined && queuedTargetMeta) {
          const indexedCandidate =
            queuedTargetMeta.targetBlockIndex >= 0 &&
            queuedTargetMeta.targetBlockIndex < host.children.length
              ? host.children[queuedTargetMeta.targetBlockIndex]
              : null;
          if (indexedCandidate && isBlockElement(indexedCandidate)) {
            if (queuedTargetMeta.caretInTarget || indexedCandidate !== preQueueResolvedBlock) {
              targetBlock = indexedCandidate;
            } else {
              return false;
            }
          } else if (
            queuedTargetMeta.caretInTarget &&
            preQueueResolvedBlock &&
            preQueueResolvedBlock.isConnected &&
            (preQueueResolvedBlock === host || host.contains(preQueueResolvedBlock))
          ) {
            targetBlock = preQueueResolvedBlock;
          } else {
            return false;
          }
        } else {
          return false;
        }
      } else if (targetBlock !== host && !host.contains(targetBlock)) {
        return false;
      }
    }

    // Same-tick async flush queue: if a prior async framework edit has not flushed to the DOM
    // yet, defer this edit onto a microtask (or macrotask if the prior edit still hasn't flushed)
    // so overlapping edits never collide or get dropped.
    const prevGen = hostEditGen.get(host);
    const pendingAsyncGen = hostAsyncFlushPending.get(host);
    const pendingAsyncInfo = hostExpectedAsyncText.get(host);
    if (
      remainingQueueDefers > 0 &&
      prevGen !== undefined &&
      pendingAsyncGen === prevGen &&
      pendingAsyncInfo !== undefined &&
      pendingAsyncInfo.block.isConnected &&
      typeof queueMicrotask === 'function'
    ) {
      const pendingSettledInChild =
        pendingAsyncInfo.block === host &&
        preQueueResolvedBlock !== null &&
        preQueueResolvedBlock !== host &&
        matchesBlockText(preQueueResolvedBlock, pendingAsyncInfo.expectedText, host);
      const queuedTargetBlock =
        resolveHostChildTargetBlock(
          host,
          targetBlock ?? preQueueResolvedBlock,
          preQueueResolvedBlock,
          waitedAsyncGen,
          start,
          end
        ) ?? preQueueResolvedBlock;
      const samePendingBlock =
        queuedTargetBlock === pendingAsyncInfo.block ||
        (targetBlock === host &&
          preQueueResolvedBlock === pendingAsyncInfo.block &&
          collectContentUnitsWithCaret(host, null, 0, false, host).text === '');
      const domStillUnflushed = pendingAsyncInfo.isMultiBlock
        ? pendingAsyncInfo.beforeHostText !== undefined &&
          normalizeNbsp(host.textContent ?? '') === pendingAsyncInfo.beforeHostText &&
          (!pendingAsyncInfo.endBlock || pendingAsyncInfo.endBlock.isConnected)
        : !matchesBlockText(pendingAsyncInfo.block, pendingAsyncInfo.expectedText, host) &&
          matchesBlockText(pendingAsyncInfo.block, pendingAsyncInfo.beforeText, host);
      if (samePendingBlock && !pendingSettledInChild && domStillUnflushed) {
        const isFirstWaitForGen = pendingAsyncGen !== waitedAsyncGen;
        const nextSameGenDefers = isFirstWaitForGen ? 0 : sameGenDefers + 1;
        if (isFirstWaitForGen) {
          const prevLatest = pendingAsyncInfo.latestExpectedText;
          const qStart = Math.max(0, Math.min(start, prevLatest.length));
          const qEnd = Math.max(qStart, Math.min(end, prevLatest.length));
          const qRepl = normalizeNbsp(replacement);
          const nextLatest =
            prevLatest.slice(0, qStart) +
            qRepl +
            prevLatest.slice(qEnd);
          pendingAsyncInfo.latestExpectedText = nextLatest;
          pendingAsyncInfo.latestExpectedCaret =
            newCaretOffset !== undefined
              ? Math.max(0, Math.min(newCaretOffset, nextLatest.length))
              : qStart + qRepl.length;
        }
        const nextTargetMeta = queuedTargetMeta ?? {
          targetBlockIndex:
            targetBlock && targetBlock !== host && targetBlock.parentElement === host
              ? Array.prototype.indexOf.call(host.children, targetBlock)
              : -1,
          caretInTarget: !targetBlock || preQueueResolvedBlock === targetBlock,
        };
        const runDeferred = (): void => {
          EditorAdapter.replaceRangeInternal(
            el,
            start,
            end,
            replacement,
            newCaretOffset,
            targetBlock,
            onAsyncFlushSettled,
            allowMisplacedRecovery,
            pendingAsyncGen,
            remainingQueueDefers - 1,
            nextSameGenDefers,
            nextTargetMeta
          );
        };
        if (isFirstWaitForGen) {
          queueMicrotask(runDeferred);
        } else if (nextSameGenDefers === 1 && typeof setTimeout === 'function') {
          setTimeout(runDeferred, 0);
        } else {
          const raf =
            doc.defaultView?.requestAnimationFrame?.bind(doc.defaultView) ??
            (typeof requestAnimationFrame === 'function' ? requestAnimationFrame : null);
          if (raf) {
            raf(runDeferred);
          } else if (typeof setTimeout === 'function') {
            setTimeout(runDeferred, 16);
          } else {
            queueMicrotask(runDeferred);
          }
        }
        return true;
      }
    }

    const scheduledGen = bumpHostEditGen(host);

    const deepActiveInit = getDeepActiveElement(doc);
    if (deepActiveInit !== host && !host.contains(deepActiveInit)) {
      host.focus?.({ preventScroll: true });
    }

    const hasSelApi = Boolean(getSelectionForNode(host) ?? getDocumentSelection(doc));
    const curSelInfo = getSelectionRangeForHost(host);
    const selPos = curSelInfo
      ? {
          anchorNode: curSelInfo.range.startContainer,
          anchorOffset: curSelInfo.range.startOffset,
        }
      : null;
    const selResolvedBlock = selPos
      ? resolveBlockAndAnchor(host, selPos.anchorNode, selPos.anchorOffset).block
      : null;
    const effectiveTargetBlock = resolveHostChildTargetBlock(
      host,
      targetBlock,
      selResolvedBlock,
      waitedAsyncGen,
      start,
      end
    );
    const { block, localAnchor, localOffset } = resolveBlockContext(host, effectiveTargetBlock);

    const hasExplicitDifferentTargetBlock =
      targetBlock !== undefined &&
      targetBlock !== null &&
      selResolvedBlock !== null &&
      selResolvedBlock !== block &&
      !(targetBlock === host && selResolvedBlock === host);
    const selInsideTargetBlock = !hasExplicitDifferentTargetBlock;
    const savedOutsideBlock = hasExplicitDifferentTargetBlock ? selResolvedBlock : null;
    const savedOutsideBlockIndex =
      savedOutsideBlock && savedOutsideBlock.parentElement === host
        ? Array.prototype.indexOf.call(host.children, savedOutsideBlock)
        : -1;
    const savedOutsideCaretOffset =
      hasExplicitDifferentTargetBlock && savedOutsideBlock && selPos
        ? collectContentUnitsWithCaret(
            savedOutsideBlock,
            resolveBlockAndAnchor(host, selPos.anchorNode, selPos.anchorOffset).localAnchor,
            resolveBlockAndAnchor(host, selPos.anchorNode, selPos.anchorOffset).localOffset,
            false,
            host
          ).caretOffset
        : 0;
    const savedOutsideRange =
      hasExplicitDifferentTargetBlock && curSelInfo
        ? curSelInfo.range.cloneRange()
        : null;
    const savedOutsideStartNode = savedOutsideRange?.startContainer ?? null;
    const targetBlockIndex =
      block.parentElement === host ? Array.prototype.indexOf.call(host.children, block) : -1;

    const beforeCollected = collectContentUnitsWithCaret(
      block,
      localAnchor,
      localOffset,
      false,
      host
    );
    const units = beforeCollected.units;
    // Normalize Chrome's NBSP (\u00A0) -> ASCII space so prefix/suffix diffs never break at English/CJK boundaries!
    const beforeText = beforeCollected.text;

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
      if (hasSelApi && selInsideTargetBlock) {
        const curCaret = beforeCollected.caretOffset;
        const liveSel = getSelectionRangeForHost(host);
        if (
          !liveSel ||
          localAnchor === null ||
          !liveSel.isCollapsed ||
          curCaret !== targetCaret
        ) {
          const caretPos = resolveOffsetPosition(units, block, targetCaret, false);
          const caretRange = doc.createRange();
          caretRange.setStart(caretPos.node, caretPos.offset);
          caretRange.collapse(true);
          if (applyRangeToSelection(host, caretRange)) {
            doc.dispatchEvent(new Event('selectionchange'));
          }
        }
      }
      return true;
    }

    const startPos = resolveOffsetPosition(
      units,
      block,
      diffStart,
      diffStart < diffEnd
    );
    const endPos = resolveOffsetPosition(units, block, diffEnd, false);

    const range = doc.createRange();
    range.setStart(startPos.node, startPos.offset);
    range.setEnd(endPos.node, endPos.offset);

    // Avoid unnecessary selection churn when selection is already collapsed at exact insertion offset
    const alreadyCollapsedAtInsert =
      diffStart === diffEnd &&
      curSelInfo !== null &&
      curSelInfo.isCollapsed &&
      selInsideTargetBlock &&
      localAnchor !== null &&
      beforeCollected.caretOffset === diffStart;

    if (hasSelApi && !alreadyCollapsedAtInsert) {
      if (applyRangeToSelection(host, range)) {
        doc.dispatchEvent(new Event('selectionchange'));
      }
    }

    const isPureDelete = diffReplacement === '' && diffStart < diffEnd;
    const beforeFullText = collectContentUnitsWithCaret(block, null, 0, true, host).text;

    const measureDomResult = (): {
      postBlock: HTMLElement;
      afterText: string;
      domUnchanged: boolean;
    } => {
      const readPostBlock = (
        target: HTMLElement,
        localAnchor: Node | null,
        localOffset: number
      ): { afterText: string; afterWithTrailing: string | null } => {
        const afterCollected = collectContentUnitsWithCaret(
          target,
          localAnchor,
          localOffset,
          false,
          host
        );
        const afterWithTrailing =
          expectedText.length > afterCollected.text.length &&
          beforeFullText !== expectedText
            ? collectContentUnitsWithCaret(target, null, 0, true, host).text
            : null;
        const afterText =
          afterCollected.text === expectedText
            ? afterCollected.text
            : afterWithTrailing === expectedText
              ? expectedText
              : afterCollected.text;
        return { afterText, afterWithTrailing };
      };

      // Re-resolve active block if a rich editor (ProseMirror/Lexical/Quill/Slate) replaced the <p> node
      let postBlock: HTMLElement;
      let postLocalAnchor: Node | null;
      let postLocalOffset: number;
      if (block.isConnected) {
        postBlock = block;
        ({ localAnchor: postLocalAnchor, localOffset: postLocalOffset } =
          resolveTargetBlockAnchor(host, postBlock));
      } else {
        const postResolved = resolveBlockContext(host);
        postBlock = postResolved.block;
        postLocalAnchor = postResolved.localAnchor;
        postLocalOffset = postResolved.localOffset;
      }
      let { afterText, afterWithTrailing } = readPostBlock(
        postBlock,
        postLocalAnchor,
        postLocalOffset
      );

      // Re-measure against the resolved child block if synchronous beforeinput/execCommand
      // wrapped an empty or inline host into a child paragraph (<p>).
      if (
        !hasExplicitDifferentTargetBlock &&
        postBlock === host &&
        block.isConnected &&
        afterText === '' &&
        afterText !== expectedText
      ) {
        const curResolved = resolveBlockContext(host);
        if (
          curResolved.block &&
          curResolved.block !== host &&
          host.contains(curResolved.block)
        ) {
          postBlock = curResolved.block;
          ({ afterText, afterWithTrailing } = readPostBlock(
            postBlock,
            curResolved.localAnchor,
            curResolved.localOffset
          ));
        }
      }

      const domUnchanged =
        !(hasExplicitDifferentTargetBlock && !block.isConnected) &&
        (afterText === beforeText ||
          (!(afterText === expectedText && beforeText !== expectedText) &&
            postBlock === block &&
            (afterWithTrailing ??
              collectContentUnitsWithCaret(postBlock, null, 0, true, host).text) ===
              beforeFullText));
      return { postBlock, afterText, domUnchanged };
    };

    const dispatchOutcome = runBeforeInputAndExecCommandSteps(
      host,
      doc,
      range,
      diffReplacement,
      expectedText,
      block,
      isPureDelete,
      false,
      measureDomResult
    );
    const {
      applied,
      asyncFrameworkPending,
      synchronousMismatch,
      frameworkPendingMicrotask,
    } = dispatchOutcome;
    let liveBlock: HTMLElement = dispatchOutcome.liveBlock;

    const restoreCaretOnBlock = (targetEl: HTMLElement, forceWhenNotApplied = true): void => {
      if (!hasSelApi) return;
      const { localAnchor: targetLocalAnchor, localOffset: targetLocalOffset } =
        resolveTargetBlockAnchor(host, targetEl);
      const inTarget = targetLocalAnchor !== null;
      const curCollected = collectContentUnitsWithCaret(
        targetEl,
        targetLocalAnchor,
        targetLocalOffset,
        false,
        host
      );
      let updatedUnits = curCollected.units;
      if (expectedText.length > sumUnitLengths(updatedUnits)) {
        const withTrailing = collectContentUnitsWithCaret(targetEl, null, 0, true, host);
        if (sumUnitLengths(withTrailing.units) >= targetCaret) {
          updatedUnits = withTrailing.units;
        }
      }
      const actualCaret = inTarget ? curCollected.caretOffset : -1;
      const liveSel = getSelectionRangeForHost(host);
      if (
        (forceWhenNotApplied && !applied) ||
        !liveSel ||
        !liveSel.isCollapsed ||
        actualCaret !== targetCaret
      ) {
        const caretPos = resolveOffsetPosition(
          updatedUnits,
          targetEl,
          targetCaret,
          false
        );
        const caretRange = doc.createRange();
        caretRange.setStart(caretPos.node, caretPos.offset);
        caretRange.collapse(true);
        if (applyRangeToSelection(host, caretRange)) {
          doc.dispatchEvent(new Event('selectionchange'));
        }
      }
    };

    let outsideRestored = false;
    const restoreSavedOutside = (): void => {
      outsideRestored = true;
      if (!hasSelApi) return;
      if (
        savedOutsideRange &&
        savedOutsideRange.startContainer.isConnected &&
        savedOutsideRange.startContainer === savedOutsideStartNode &&
        (!savedOutsideBlock || savedOutsideBlock.isConnected) &&
        (savedOutsideRange.startContainer === host ||
          host.contains(savedOutsideRange.startContainer))
      ) {
        if (applyRangeToSelection(host, savedOutsideRange)) {
          doc.dispatchEvent(new Event('selectionchange'));
        }
        return;
      }
      if (savedOutsideBlockIndex >= 0 && savedOutsideBlockIndex < host.children.length) {
        const candidateBlock = host.children[savedOutsideBlockIndex];
        if (isBlockElement(candidateBlock)) {
          const collected = collectContentUnitsWithCaret(candidateBlock, null, 0, false, host);
          const pos = resolveOffsetPosition(
            collected.units,
            candidateBlock,
            savedOutsideCaretOffset,
            false
          );
          const r = doc.createRange();
          r.setStart(pos.node, pos.offset);
          r.collapse(true);
          if (applyRangeToSelection(host, r)) {
            doc.dispatchEvent(new Event('selectionchange'));
          }
        }
      }
    };

    if (!applied && synchronousMismatch) {
      if (savedOutsideRange && hasSelApi) {
        restoreSavedOutside();
      } else if (hasSelApi && selInsideTargetBlock) {
        restoreCaretOnBlock(liveBlock);
      }
      return false;
    }

    if (!applied) {
      if (startPos.node === endPos.node && startPos.node.nodeType === 3) {
        (startPos.node as Text).replaceData(
          startPos.offset,
          endPos.offset - startPos.offset,
          diffReplacement
        );
      } else if (
        startPos.node === endPos.node &&
        startPos.node.nodeType === 1 &&
        diffStart === diffEnd
      ) {
        if (diffReplacement.length > 0) {
          const textNode = doc.createTextNode(diffReplacement);
          const refNode = startPos.node.childNodes[startPos.offset] ?? null;
          startPos.node.insertBefore(textNode, refNode);
        }
      } else {
        range.deleteContents();
        if (diffReplacement.length > 0) {
          range.insertNode(doc.createTextNode(diffReplacement));
        }
      }
      dispatchSafeInputEvent(
        host,
        diffReplacement,
        isPureDelete ? 'deleteContentBackward' : 'insertText'
      );
      liveBlock = block.isConnected ? block : host;
    }

    if (asyncFrameworkPending) {
      hostAsyncFlushPending.set(host, scheduledGen);
      hostExpectedAsyncText.set(host, {
        block: liveBlock,
        beforeText,
        replaceStart: safeStart,
        replaceEnd: safeEnd,
        expectedText,
        latestExpectedText: expectedText,
        latestExpectedCaret: targetCaret,
        selectionCleared: true,
        asyncSelectionRange: {
          startContainer: range.startContainer,
          startOffset: range.startOffset,
          endContainer: range.endContainer,
          endOffset: range.endOffset,
        },
      });
    }

    let microtaskToken: number | undefined;
    if (frameworkPendingMicrotask && typeof queueMicrotask === 'function') {
      microtaskToken = ++nextFrameworkMicrotaskToken;
      hostFrameworkMicrotaskPending.set(host, microtaskToken);
    }
    const clearFrameworkMicrotaskToken = (): void => {
      if (
        microtaskToken !== undefined &&
        hostFrameworkMicrotaskPending.get(host) === microtaskToken
      ) {
        hostFrameworkMicrotaskPending.delete(host);
      }
    };

    if (savedOutsideRange && hasSelApi && !asyncFrameworkPending) {
      restoreSavedOutside();
    } else if (hasSelApi && !asyncFrameworkPending) {
      // Verify actual caret position inside liveBlock so caret never jumps back to a previous word,
      // EXCEPT synchronously when an async editor framework (Lexical/Slate) intercepted beforeinput
      // and has not flushed its DOM update yet (touching Selection against stale DOM pulls caret back).
      restoreCaretOnBlock(liveBlock);
    }

    // Out-of-band / async edit guard: verify on microtask that once DOM matches `expectedText`,
    // the caret is at `targetCaret` (or restore selection in an external block after commit).
    const isOutOfBandEdit = targetCaret !== diffStart + diffReplacement.length;
    if (
      hasSelApi &&
      (savedOutsideRange
        ? asyncFrameworkPending
        : selInsideTargetBlock && (isOutOfBandEdit || asyncFrameworkPending)) &&
      typeof queueMicrotask === 'function'
    ) {
      let interactionAttached = false;
      const cleanupInteraction = (): void => {
        if (hostAsyncFlushPending.get(host) === scheduledGen) {
          hostAsyncFlushPending.delete(host);
          hostExpectedAsyncText.delete(host);
        }
        if (hostPendingOutsideRestore.get(host) === onKeyDown) {
          hostPendingOutsideRestore.delete(host);
        }
        if (!interactionAttached) return;
        interactionAttached = false;
        doc.removeEventListener('pointerdown', onPointerDown, true);
        doc.removeEventListener('keydown', onKeyDown, true);
      };
      const onPointerDown = (): void => {
        if (hostEditGen.get(host) === scheduledGen) {
          bumpHostEditGen(host);
        }
        cleanupInteraction();
      };
      const onKeyDown = (ev?: KeyboardEvent): void => {
        if (isBareModifierKey(ev)) {
          return;
        }
        if (!savedOutsideRange && ev?.defaultPrevented) {
          return;
        }
        if (hostEditGen.get(host) === scheduledGen) {
          const deepActiveNow = getDeepActiveElement(doc);
          if (
            savedOutsideRange &&
            !outsideRestored &&
            (deepActiveNow === host || host.contains(deepActiveNow))
          ) {
            restoreSavedOutside();
          }
          bumpHostEditGen(host);
        }
        cleanupInteraction();
      };
      interactionAttached = true;
      if (savedOutsideRange) {
        hostPendingOutsideRestore.set(host, onKeyDown);
      }
      doc.addEventListener('pointerdown', onPointerDown, true);
      doc.addEventListener('keydown', onKeyDown, true);

      const findLiveTargetBlock = (candidate: HTMLElement): HTMLElement | null | undefined => {
        if (candidate.isConnected) return candidate;
        if (targetBlock && targetBlock.isConnected) return targetBlock;
        if (
          hasExplicitDifferentTargetBlock &&
          targetBlockIndex >= 0 &&
          targetBlockIndex < host.children.length
        ) {
          const child = host.children[targetBlockIndex];
          if (isBlockElement(child) && child !== savedOutsideBlock) {
            return child;
          }
        }
        return undefined;
      };

      const verifyCaretAfterFlush = (): boolean => {
        if (hostEditGen.get(host) !== scheduledGen) return true;
        const deepActiveNow = getDeepActiveElement(doc);
        if (deepActiveNow !== host && !host.contains(deepActiveNow)) return true;
        let microBlock = liveBlock;
        let microLocalAnchor: Node | null;
        let microLocalOffset = 0;
        if (liveBlock.isConnected) {
          ({ localAnchor: microLocalAnchor, localOffset: microLocalOffset } =
            resolveTargetBlockAnchor(host, liveBlock));
        } else {
          const fallbackBlock =
            hasExplicitDifferentTargetBlock &&
            targetBlockIndex >= 0 &&
            targetBlockIndex < host.children.length &&
            isBlockElement(host.children[targetBlockIndex]) &&
            host.children[targetBlockIndex] !== savedOutsideBlock
              ? (host.children[targetBlockIndex] as HTMLElement)
              : null;
          if (fallbackBlock) {
            microBlock = fallbackBlock;
            ({ localAnchor: microLocalAnchor, localOffset: microLocalOffset } =
              resolveTargetBlockAnchor(host, fallbackBlock));
          } else {
            const microResolved = resolveBlockContext(host);
            microBlock = microResolved.block;
            microLocalAnchor = microResolved.localAnchor;
            microLocalOffset = microResolved.localOffset;
          }
        }
        const microCollected = collectContentUnitsWithCaret(
          microBlock,
          microLocalAnchor,
          microLocalOffset,
          false,
          host
        ).text;
        let microText =
          microCollected === expectedText ||
          (expectedText.length > microCollected.length &&
            collectContentUnitsWithCaret(microBlock, null, 0, true, host).text === expectedText)
            ? expectedText
            : microCollected;
        if (
          !hasExplicitDifferentTargetBlock &&
          liveBlock.isConnected &&
          microText !== expectedText
        ) {
          const curResolved = resolveBlockContext(host).block;
          if (
            curResolved &&
            curResolved !== liveBlock &&
            curResolved !== savedOutsideBlock &&
            (liveBlock === host || liveBlock.contains(curResolved)) &&
            EditorAdapter.getBlockText(host, liveBlock) === ''
          ) {
            const resolvedAnchor = resolveTargetBlockAnchor(host, curResolved);
            const resolvedCollected = collectContentUnitsWithCaret(
              curResolved,
              resolvedAnchor.localAnchor,
              resolvedAnchor.localOffset,
              false,
              host
            ).text;
            const resolvedMatches =
              resolvedCollected === expectedText ||
              (expectedText.length > resolvedCollected.length &&
                collectContentUnitsWithCaret(curResolved, null, 0, true, host).text ===
                  expectedText);
            if (resolvedMatches) {
              microBlock = curResolved;
              microLocalAnchor = resolvedAnchor.localAnchor;
              microLocalOffset = resolvedAnchor.localOffset;
              microText = expectedText;
            }
          }
        }
        if (
          microText === expectedText &&
          !(hasExplicitDifferentTargetBlock && microBlock === savedOutsideBlock)
        ) {
          if (hostAsyncFlushPending.get(host) === scheduledGen) {
            hostAsyncFlushPending.delete(host);
            hostExpectedAsyncText.delete(host);
          }
          if (savedOutsideRange) {
            restoreSavedOutside();
          } else {
            restoreCaretOnBlock(microBlock, false);
          }
          if (asyncFrameworkPending) {
            onAsyncFlushSettled?.(microBlock);
          }
          return true;
        }
        if (
          allowMisplacedRecovery &&
          asyncFrameworkPending &&
          isOutOfBandEdit &&
          microText !== beforeText
        ) {
          const misplacedIdx = findMisplacedInsertionOffset(
            beforeText,
            diffReplacement,
            diffStart,
            diffEnd,
            microText,
            beforeCollected.caretOffset
          );
          if (misplacedIdx >= 0) {
            if (hostAsyncFlushPending.get(host) === scheduledGen) {
              hostAsyncFlushPending.delete(host);
              hostExpectedAsyncText.delete(host);
            }
            if (savedOutsideRange) {
              restoreSavedOutside();
            }
            const applyCorrectReplace = (): void => {
              EditorAdapter.replaceRangeInternal(
                el,
                safeStart,
                safeEnd,
                normReplacement,
                targetCaret,
                findLiveTargetBlock(microBlock),
                onAsyncFlushSettled,
                false
              );
            };
            let chained = false;
            const deleted = EditorAdapter.replaceRangeInternal(
              el,
              misplacedIdx,
              misplacedIdx + diffReplacement.length,
              '',
              beforeCollected.caretOffset,
              findLiveTargetBlock(microBlock),
              () => {
                chained = true;
                applyCorrectReplace();
              },
              false
            );
            if (deleted && !EditorAdapter.isAsyncFlushPending(host) && !chained) {
              queueMicrotask(applyCorrectReplace);
            }
            return true;
          }
        }
        return false;
      };
      queueMicrotask(() => {
        let rafScheduled = false;
        let verified = false;
        try {
          clearFrameworkMicrotaskToken();
          if (hostEditGen.get(host) !== scheduledGen) {
            verified = true;
            return;
          }
          verified = verifyCaretAfterFlush();
          if (verified) {
            return;
          }
          const raf =
            doc.defaultView?.requestAnimationFrame?.bind(doc.defaultView) ??
            (typeof requestAnimationFrame === 'function' ? requestAnimationFrame : null);
          if (raf) {
            raf(() => {
              let rafVerified = false;
              try {
                if (hostEditGen.get(host) === scheduledGen) {
                  rafVerified = verifyCaretAfterFlush();
                  if (!rafVerified && savedOutsideRange) {
                    restoreSavedOutside();
                  }
                }
              } finally {
                cleanupInteraction();
              }
            });
            rafScheduled = true;
          }
        } finally {
          if (!rafScheduled) {
            if (!verified && savedOutsideRange && hostEditGen.get(host) === scheduledGen) {
              restoreSavedOutside();
            }
            cleanupInteraction();
          }
        }
      });
    } else if ((asyncFrameworkPending || frameworkPendingMicrotask) && typeof queueMicrotask === 'function') {
      queueMicrotask(() => {
        clearFrameworkMicrotaskToken();
        if (hostAsyncFlushPending.get(host) === scheduledGen) {
          hostAsyncFlushPending.delete(host);
          hostExpectedAsyncText.delete(host);
        }
        if (hostEditGen.get(host) === scheduledGen) {
          if (savedOutsideRange && asyncFrameworkPending) {
            restoreSavedOutside();
          }
          if (asyncFrameworkPending) {
            onAsyncFlushSettled?.();
          }
        }
      });
    }

    return true;
  }

  static updateUncertainHighlights(
    el: HTMLElement,
    ranges: TextRange[],
    targetBlock?: HTMLElement | null,
    trackedStyles?: Set<HTMLStyleElement>
  ): void {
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
      isGoogleDocsInputElement(el) ||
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

    const host = getContentEditableHost(el) ?? el;
    ensureHighlightStyleInjected(doc, host, trackedStyles);

    const { block, localAnchor, localOffset } = resolveBlockContext(host, targetBlock);

    const { units } = collectContentUnitsWithCaret(
      block,
      localAnchor,
      localOffset,
      false,
      host
    );
    const totalLen = sumUnitLengths(units);

    const domRanges: Range[] = [];
    for (const r of ranges) {
      const start = Math.max(0, Math.min(r.start, totalLen));
      const end = Math.max(start, Math.min(r.end, totalLen));
      if (end <= start) {
        continue;
      }
      const startPos = resolveOffsetPosition(units, block, start, true);
      const endPos = resolveOffsetPosition(units, block, end, false);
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

  getHostElement(el: HTMLElement): HTMLElement {
    return EditorAdapter.getHostElement(el);
  }

  getActiveBlock(el: HTMLElement): HTMLElement | null {
    return EditorAdapter.getActiveBlock(el);
  }

  getBlockText(el: HTMLElement, targetBlock?: HTMLElement | null): string | null {
    return EditorAdapter.getBlockText(el, targetBlock);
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

  getSelectionInfo(el: HTMLElement): SelectionRangeInfo | null {
    return EditorAdapter.getSelectionInfo(el);
  }

  hasSelection(el: HTMLElement): boolean {
    return EditorAdapter.hasSelection(el);
  }

  clearAsyncSelectionTracking(el: HTMLElement): void {
    EditorAdapter.clearAsyncSelectionTracking(el);
  }

  deleteSelection(
    el: HTMLElement,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void,
    preReadSelInfo?: SelectionRangeInfo | null
  ): boolean {
    return EditorAdapter.deleteSelection(el, onAsyncFlushSettled, preReadSelInfo);
  }

  replaceSelection(
    el: HTMLElement,
    replacement: string,
    newCaretOffset?: number,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void,
    preReadSelInfo?: SelectionRangeInfo | null
  ): boolean {
    return EditorAdapter.replaceSelection(
      el,
      replacement,
      newCaretOffset,
      onAsyncFlushSettled,
      preReadSelInfo
    );
  }

  isAsyncFlushPending(el: HTMLElement): boolean {
    return EditorAdapter.isAsyncFlushPending(el);
  }

  getPendingAsyncFlush(el: HTMLElement): PendingAsyncFlushInfo | null {
    return EditorAdapter.getPendingAsyncFlush(el);
  }

  isFrameworkMicrotaskPending(el: HTMLElement): boolean {
    return EditorAdapter.isFrameworkMicrotaskPending(el);
  }

  restorePendingOutsideSelection(el: HTMLElement, ev?: KeyboardEvent): void {
    EditorAdapter.restorePendingOutsideSelection(el, ev);
  }

  replaceRange(
    el: HTMLElement,
    start: number,
    end: number,
    replacement: string,
    newCaretOffset?: number,
    targetBlock?: HTMLElement | null,
    onAsyncFlushSettled?: (settledBlock?: HTMLElement) => void
  ): boolean {
    return EditorAdapter.replaceRange(
      el,
      start,
      end,
      replacement,
      newCaretOffset,
      targetBlock,
      onAsyncFlushSettled
    );
  }

  private readonly trackedHighlightStyles = new Set<HTMLStyleElement>();

  updateUncertainHighlights(
    el: HTMLElement,
    ranges: TextRange[],
    targetBlock?: HTMLElement | null
  ): void {
    EditorAdapter.updateUncertainHighlights(
      el,
      ranges,
      targetBlock,
      this.trackedHighlightStyles
    );
  }

  cleanupHighlightStyles(): void {
    const cssAny = (typeof CSS !== 'undefined' ? CSS : undefined) as
      | { highlights?: HighlightRegistryLike }
      | undefined;
    cssAny?.highlights?.delete(UNCERTAIN_HIGHLIGHT_NAME);
    for (const styleEl of this.trackedHighlightStyles) {
      const root = styleEl.getRootNode?.();
      if (isShadowRootNode(root)) {
        injectedHighlightShadowRoots.delete(root);
      }
      styleEl.remove();
    }
    this.trackedHighlightStyles.clear();
  }
}

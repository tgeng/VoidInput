// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import { VoidInputController } from '../src/content/controller';
import {
  CaretIndicator,
  getCaretClientRect,
  getRangeClientRect,
} from '../src/content/caret-indicator';
import {
  EditorAdapter,
  applyRangeToSelection,
  collectAncestorShadowRoots,
  getDeepActiveElement,
  getSelectionForNode,
  getSelectionRangeForHost,
} from '../src/content/editor-adapter';
import type { LexiconData } from '../src/shared/types';

function loadTestLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

function fireKey(
  target: HTMLElement,
  key: string,
  opts: Partial<KeyboardEventInit> = {}
): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    composed: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  target.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      bubbles: true,
      cancelable: true,
      composed: true,
      ...opts,
    })
  );
  return ev;
}

function typeString(target: HTMLElement, keys: string): void {
  for (const ch of keys) {
    fireKey(target, ch);
  }
}

interface NestedEditorFixture {
  outerHost: HTMLElement;
  shadowRoots: ShadowRoot[];
  innerShadowRoot: ShadowRoot;
  editor: HTMLElement;
  paragraph: HTMLParagraphElement;
}

function createNestedShadowProseMirror(depth: 1 | 3): NestedEditorFixture {
  const shadowRoots: ShadowRoot[] = [];
  const outerHost = document.createElement(depth === 1 ? 'single-editor-host' : 'app-shell');
  document.body.appendChild(outerHost);

  let currentRoot = outerHost.attachShadow({ mode: 'open' });
  shadowRoots.push(currentRoot);

  if (depth === 3) {
    const chatPanel = document.createElement('chat-panel');
    currentRoot.appendChild(chatPanel);
    currentRoot = chatPanel.attachShadow({ mode: 'open' });
    shadowRoots.push(currentRoot);

    const editorHost = document.createElement('editor-host');
    currentRoot.appendChild(editorHost);
    currentRoot = editorHost.attachShadow({ mode: 'open' });
    shadowRoots.push(currentRoot);
  }

  const editor = document.createElement('div');
  editor.setAttribute('role', 'textbox');
  editor.setAttribute('contenteditable', 'true');
  editor.className = 'ProseMirror';
  editor.tabIndex = 0;

  const paragraph = document.createElement('p');
  editor.appendChild(paragraph);
  currentRoot.appendChild(editor);

  return {
    outerHost,
    shadowRoots,
    innerShadowRoot: currentRoot,
    editor,
    paragraph,
  };
}

function makeFakeSelection(opts: {
  getRange: () => Range | null;
  setRange: (range: Range | null, direction?: 'forward' | 'backward') => void;
  allowAddRange?: boolean;
  retargetTo?: HTMLElement | null;
  getComposedRangesImpl?: (...args: unknown[]) => StaticRange[];
}): Selection {
  let direction: 'forward' | 'backward' = 'forward';

  const getRetargetedRange = (): Range | null => {
    const r = opts.getRange();
    if (!r) return null;
    if (!opts.retargetTo) return r;
    const retargeted = document.createRange();
    if (opts.retargetTo.parentNode) {
      const idx = Array.prototype.indexOf.call(
        opts.retargetTo.parentNode.childNodes,
        opts.retargetTo
      );
      retargeted.setStart(opts.retargetTo.parentNode, Math.max(0, idx));
      retargeted.collapse(true);
    } else {
      retargeted.setStart(opts.retargetTo, 0);
      retargeted.collapse(true);
    }
    return retargeted;
  };

  const sel = {
    get rangeCount() {
      return opts.getRange() ? 1 : 0;
    },
    get isCollapsed() {
      const r = opts.getRange();
      if (!r) return true;
      // Chrome retargets doc.getSelection() anchorNode/focusNode onto outerHost -> looks collapsed!
      if (opts.retargetTo) return true;
      return r.collapsed;
    },
    get anchorNode() {
      const r = opts.getRange();
      if (!r) return null;
      if (opts.retargetTo) return opts.retargetTo;
      return direction === 'backward' ? r.endContainer : r.startContainer;
    },
    get anchorOffset() {
      const r = opts.getRange();
      if (!r) return 0;
      if (opts.retargetTo) return 0;
      return direction === 'backward' ? r.endOffset : r.startOffset;
    },
    get focusNode() {
      const r = opts.getRange();
      if (!r) return null;
      if (opts.retargetTo) return opts.retargetTo;
      return direction === 'backward' ? r.startContainer : r.endContainer;
    },
    get focusOffset() {
      const r = opts.getRange();
      if (!r) return 0;
      if (opts.retargetTo) return 0;
      return direction === 'backward' ? r.startOffset : r.endOffset;
    },
    get direction() {
      return direction;
    },
    getRangeAt(index: number) {
      const r = getRetargetedRange();
      if (index !== 0 || !r) {
        throw new RangeError('Invalid selection range index');
      }
      return r;
    },
    removeAllRanges() {
      direction = 'forward';
      opts.setRange(null, 'forward');
    },
    addRange(range: Range) {
      if (opts.allowAddRange === false) {
        return;
      }
      direction = 'forward';
      opts.setRange(range.cloneRange(), 'forward');
    },
    setBaseAndExtent(
      anchorNode: Node,
      anchorOffset: number,
      focusNode: Node,
      focusOffset: number
    ) {
      const aRange = document.createRange();
      aRange.setStart(anchorNode, anchorOffset);
      aRange.collapse(true);
      const fRange = document.createRange();
      fRange.setStart(focusNode, focusOffset);
      fRange.collapse(true);
      const cmp = aRange.compareBoundaryPoints(Range.START_TO_START, fRange);
      const r = document.createRange();
      if (cmp <= 0) {
        direction = 'forward';
        r.setStart(anchorNode, anchorOffset);
        r.setEnd(focusNode, focusOffset);
      } else {
        direction = 'backward';
        r.setStart(focusNode, focusOffset);
        r.setEnd(anchorNode, anchorOffset);
      }
      opts.setRange(r, direction);
    },
    collapse(node: Node | null, offset = 0) {
      if (!node) {
        opts.setRange(null, 'forward');
        return;
      }
      const r = document.createRange();
      r.setStart(node, offset);
      r.collapse(true);
      direction = 'forward';
      opts.setRange(r, 'forward');
    },
    ...(opts.getComposedRangesImpl
      ? { getComposedRanges: opts.getComposedRangesImpl }
      : {}),
  };

  return sel as unknown as Selection;
}

describe('Shadow DOM standards support (v0.7.2)', () => {
  const lexicon = loadTestLexicon();
  const origDocGetSelection = document.getSelection.bind(document);
  const origWinGetSelection = window.getSelection.bind(window);
  const origCss = (globalThis as unknown as { CSS?: unknown }).CSS;
  const origHighlight = (globalThis as unknown as { Highlight?: unknown }).Highlight;

  beforeEach(() => {
    document.body.innerHTML = '';
  });

  afterEach(() => {
    document.getSelection = origDocGetSelection;
    window.getSelection = origWinGetSelection;
    (globalThis as unknown as { CSS?: unknown }).CSS = origCss;
    (globalThis as unknown as { Highlight?: unknown }).Highlight = origHighlight;
    document.body.innerHTML = '';
    vi.restoreAllMocks();
  });

  describe('DOM & Selection primitives across single and 3-level nested Shadow DOM', () => {
    it('resolves getDeepActiveElement through 3 levels of nested ShadowRoots and guards against cycles', () => {
      const { outerHost, shadowRoots, editor } = createNestedShadowProseMirror(3);

      editor.focus();
      expect(document.activeElement).toBe(outerHost);
      expect(document.contains(editor)).toBe(false);
      expect(editor.isConnected).toBe(true);
      expect(getDeepActiveElement(document)).toBe(editor);
      expect(collectAncestorShadowRoots(editor)).toEqual([
        shadowRoots[2],
        shadowRoots[1],
        shadowRoots[0],
      ]);

      // Verify cycle protection if a broken shadowRoot.activeElement points back to outerHost
      const cyclicHost = document.createElement('div');
      const cyclicRoot = cyclicHost.attachShadow({ mode: 'open' });
      Object.defineProperty(cyclicRoot, 'activeElement', {
        configurable: true,
        get: () => cyclicHost,
      });
      const docMock = { activeElement: cyclicHost } as unknown as Document;
      expect(getDeepActiveElement(docMock)).toBe(cyclicHost);
    });

    it('uses shadowRoot.getSelection() in single and 3-level nested Shadow DOM when doc.getSelection() is retargeted to outerHost', () => {
      for (const depth of [1, 3] as const) {
        document.body.innerHTML = '';
        const { outerHost, innerShadowRoot, editor, paragraph } =
          createNestedShadowProseMirror(depth);
        const textNode = document.createTextNode('hello');
        paragraph.appendChild(textNode);

        let innerRange: Range | null = document.createRange();
        innerRange.setStart(textNode, 5);
        innerRange.collapse(true);

        const srSel = makeFakeSelection({
          getRange: () => innerRange,
          setRange: (r) => {
            innerRange = r;
          },
          allowAddRange: true,
        });
        Object.defineProperty(innerShadowRoot, 'getSelection', {
          configurable: true,
          value: () => srSel,
        });

        // Simulate Chrome retargeting document.getSelection() onto the outermost shadow host
        const retargetedDocSel = makeFakeSelection({
          getRange: () => innerRange,
          setRange: (r) => {
            innerRange = r;
          },
          retargetTo: outerHost,
        });
        document.getSelection = () => retargetedDocSel;
        window.getSelection = () => retargetedDocSel;

        // Raw document.getSelection() points at outerHost (outside editor!)
        expect(editor.contains(document.getSelection()!.getRangeAt(0).startContainer)).toBe(
          false
        );

        expect(getSelectionForNode(editor)).toBe(srSel);
        const selInfo = getSelectionRangeForHost(editor);
        expect(selInfo).not.toBeNull();
        expect(selInfo!.range.startContainer).toBe(textNode);
        expect(selInfo!.range.startOffset).toBe(5);

        expect(EditorAdapter.getTextAndCaret(editor)).toEqual({
          text: 'hello',
          caretOffset: 5,
        });
        expect(EditorAdapter.getActiveBlock(editor)).toBe(paragraph);

        // applyRangeToSelection moves caret inside innerShadowRoot.getSelection()
        const newRange = document.createRange();
        newRange.setStart(textNode, 2);
        newRange.collapse(true);
        expect(applyRangeToSelection(editor, newRange)).toBe(true);
        expect(EditorAdapter.getTextAndCaret(editor)).toEqual({
          text: 'hello',
          caretOffset: 2,
        });
      }
    });

    it('falls back to W3C getComposedRanges({ shadowRoots }) + setBaseAndExtent when shadowRoot.getSelection is absent and doc.addRange fails', () => {
      const { outerHost, shadowRoots, editor, paragraph } = createNestedShadowProseMirror(3);
      const textNode = document.createTextNode('你好世界');
      paragraph.appendChild(textNode);

      let composedRange: Range | null = document.createRange();
      composedRange.setStart(textNode, 1);
      composedRange.setEnd(textNode, 3);

      const retargetedDocSel = makeFakeSelection({
        getRange: () => composedRange,
        setRange: (r) => {
          composedRange = r;
        },
        // Chrome refuses doc.getSelection().addRange(shadowDomRange)
        allowAddRange: false,
        retargetTo: outerHost,
        getComposedRangesImpl: (arg?: unknown) => {
          if (!composedRange) return [];
          const passedRoots: ShadowRoot[] =
            arg && typeof arg === 'object' && 'shadowRoots' in arg
              ? ((arg as { shadowRoots?: ShadowRoot[] }).shadowRoots ?? [])
              : [];
          const rootOfStart = composedRange.startContainer.getRootNode() as ShadowRoot;
          if (passedRoots.includes(rootOfStart)) {
            return [
              {
                startContainer: composedRange.startContainer,
                startOffset: composedRange.startOffset,
                endContainer: composedRange.endContainer,
                endOffset: composedRange.endOffset,
                collapsed: composedRange.collapsed,
              } as unknown as StaticRange,
            ];
          }
          // Unpierced shadow root returns retargeted StaticRange on outerHost
          return [
            {
              startContainer: outerHost.parentNode!,
              startOffset: 0,
              endContainer: outerHost.parentNode!,
              endOffset: 0,
              collapsed: true,
            } as unknown as StaticRange,
          ];
        },
      });
      document.getSelection = () => retargetedDocSel;
      window.getSelection = () => retargetedDocSel;

      // Ensure no shadowRoot exposes getSelection()
      for (const sr of shadowRoots) {
        expect((sr as unknown as { getSelection?: unknown }).getSelection).toBeUndefined();
      }

      // Raw doc.getSelection() reports retargeted outerHost AND bogus isCollapsed: true
      expect(retargetedDocSel.isCollapsed).toBe(true);
      expect(editor.contains(retargetedDocSel.getRangeAt(0).startContainer)).toBe(false);

      // VoidInput's Shadow-DOM-aware helpers pierce all 3 shadow roots cleanly!
      const selInfo = EditorAdapter.getSelectionInfo(editor);
      expect(selInfo).not.toBeNull();
      expect(selInfo!.kind).toBe('contenteditable');
      expect(selInfo!.isCollapsed).toBe(false);
      expect(selInfo!.start).toBe(1);
      expect(selInfo!.end).toBe(3);

      // applyRangeToSelection falls back to setBaseAndExtent when addRange is ignored
      const nextRange = document.createRange();
      nextRange.setStart(textNode, 4);
      nextRange.collapse(true);
      expect(applyRangeToSelection(editor, nextRange)).toBe(true);
      expect(EditorAdapter.getTextAndCaret(editor)).toEqual({
        text: '你好世界',
        caretOffset: 4,
      });

      // Also verify legacy variadic getComposedRanges(...shadowRoots) fallback
      const variadicSel = makeFakeSelection({
        getRange: () => composedRange,
        setRange: (r) => {
          composedRange = r;
        },
        allowAddRange: false,
        retargetTo: outerHost,
        getComposedRangesImpl: (...args: unknown[]) => {
          if (args.length === 1 && args[0] && typeof args[0] === 'object' && 'shadowRoots' in args[0]) {
            throw new TypeError('Legacy signature only');
          }
          const passedRoots = args as ShadowRoot[];
          if (composedRange && passedRoots.includes(shadowRoots[2])) {
            return [
              {
                startContainer: composedRange.startContainer,
                startOffset: composedRange.startOffset,
                endContainer: composedRange.endContainer,
                endOffset: composedRange.endOffset,
                collapsed: composedRange.collapsed,
              } as unknown as StaticRange,
            ];
          }
          return [];
        },
      });
      document.getSelection = () => variadicSel;
      window.getSelection = () => variadicSel;
      expect(EditorAdapter.getTextAndCaret(editor)).toEqual({
        text: '你好世界',
        caretOffset: 4,
      });
    });

    it('detects beforeinput and input in runWithInputProbe even when document-level ev.target is retargeted to outer shadow host', () => {
      const { outerHost, innerShadowRoot, editor, paragraph } =
        createNestedShadowProseMirror(3);
      const textNode = document.createTextNode('a');
      paragraph.appendChild(textNode);

      let innerRange: Range | null = document.createRange();
      innerRange.setStart(textNode, 1);
      innerRange.collapse(true);
      const srSel = makeFakeSelection({
        getRange: () => innerRange,
        setRange: (r) => {
          innerRange = r;
        },
      });
      Object.defineProperty(innerShadowRoot, 'getSelection', {
        configurable: true,
        value: () => srSel,
      });

      const docEvents: Array<{ target: EventTarget | null; inPath: boolean }> = [];
      const onDocBeforeInput = (ev: Event) => {
        docEvents.push({
          target: ev.target,
          inPath: ev.composedPath().includes(editor),
        });
      };
      document.addEventListener('beforeinput', onDocBeforeInput, false);

      // Attach an async ProseMirror/Lexical-style handler on the outer shadow root!
      let observedBeforeInputOnShadowRoot = false;
      innerShadowRoot.addEventListener('beforeinput', (ev) => {
        observedBeforeInputOnShadowRoot = true;
        ev.preventDefault();
        ev.stopPropagation();
        // Synchronously emulate framework updating DOM inside ShadowRoot
        textNode.data = 'ab';
      });

      editor.focus();
      const ok = EditorAdapter.replaceRange(editor, 1, 1, 'b', 2, paragraph);
      document.removeEventListener('beforeinput', onDocBeforeInput, false);

      expect(ok).toBe(true);
      expect(observedBeforeInputOnShadowRoot).toBe(true);
      expect(EditorAdapter.getTextAndCaret(editor)).toEqual({
        text: 'ab',
        caretOffset: 2,
      });
      expect(docEvents.length).toBe(0); // stopped cleanly on innerShadowRoot, yet probe saw it!

      // Now let beforeinput bubble all the way to document -> doc listener sees retargeted outerHost!
      const newText = document.createTextNode('xy');
      paragraph.textContent = '';
      paragraph.appendChild(newText);
      innerRange = document.createRange();
      innerRange.setStart(newText, 2);
      innerRange.collapse(true);

      const { editor: editor2, paragraph: p2, outerHost: host2, innerShadowRoot: sr2 } =
        createNestedShadowProseMirror(3);
      const t2 = document.createTextNode('xy');
      p2.appendChild(t2);
      let r2: Range | null = document.createRange();
      r2.setStart(t2, 2);
      r2.collapse(true);
      Object.defineProperty(sr2, 'getSelection', {
        configurable: true,
        value: () =>
          makeFakeSelection({
            getRange: () => r2,
            setRange: (nr) => {
              r2 = nr;
            },
          }),
      });
      editor2.focus();
      const observedAtDoc: Array<{ target: EventTarget | null; hasHostInPath: boolean }> = [];
      const docListener = (ev: Event) => {
        observedAtDoc.push({
          target: ev.target,
          hasHostInPath: ev.composedPath().includes(editor2),
        });
      };
      document.addEventListener('beforeinput', docListener, false);
      const ok2 = EditorAdapter.replaceRange(editor2, 2, 2, 'z', 3, p2);
      document.removeEventListener('beforeinput', docListener, false);

      expect(ok2).toBe(true);
      expect(observedAtDoc.length).toBeGreaterThan(0);
      expect(observedAtDoc[0].target).toBe(host2);
      expect(observedAtDoc[0].hasHostInPath).toBe(true);
      expect(EditorAdapter.getTextAndCaret(editor2)).toEqual({
        text: 'xyz',
        caretOffset: 3,
      });
    });
  });

  describe('VoidInputController full E2E inside nested Shadow DOM', () => {
    it('supports focus detection (composedPath & init deepActive), Xiaohe typing, punct, Space, Backspace, selection replacement, ReselectBar, CSS.highlights injection/cleanup, and CaretIndicator rects', async () => {
      const { outerHost, shadowRoots, innerShadowRoot, editor, paragraph } =
        createNestedShadowProseMirror(3);

      let innerRange: Range | null = document.createRange();
      innerRange.setStart(paragraph, 0);
      innerRange.collapse(true);

      const srSel = makeFakeSelection({
        getRange: () => innerRange,
        setRange: (r) => {
          innerRange = r;
        },
        allowAddRange: true,
      });
      Object.defineProperty(innerShadowRoot, 'getSelection', {
        configurable: true,
        value: () => srSel,
      });

      // Retarget document.getSelection() to outerHost (exact Chrome behavior)
      const retargetedDocSel = makeFakeSelection({
        getRange: () => innerRange,
        setRange: (r) => {
          innerRange = r;
        },
        retargetTo: outerHost,
      });
      document.getSelection = () => retargetedDocSel;
      window.getSelection = () => retargetedDocSel;

      // Mock CSS.highlights + Highlight constructor
      const highlightSets = new Map<string, { ranges: AbstractRange[] }>();
      class MockHighlight {
        ranges: AbstractRange[];
        constructor(...ranges: AbstractRange[]) {
          this.ranges = ranges;
        }
      }
      (globalThis as unknown as { CSS?: unknown }).CSS = {
        highlights: {
          set: (name: string, hl: { ranges: AbstractRange[] }) => {
            highlightSets.set(name, hl);
          },
          delete: (name: string) => highlightSets.delete(name),
        },
      };
      (globalThis as unknown as { Highlight?: unknown }).Highlight = MockHighlight;

      // Mock geometric rects on paragraph/editor & Range.prototype so CaretIndicator & getRangeClientRect
      // verify both empty-paragraph fallback (left=112) and active text range rects (left=140).
      editor.getBoundingClientRect = () =>
        ({ left: 100, top: 200, right: 500, bottom: 260, width: 400, height: 60, x: 100, y: 200 }) as DOMRect;
      paragraph.getBoundingClientRect = () =>
        ({ left: 112, top: 210, right: 488, bottom: 234, width: 376, height: 24, x: 112, y: 210 }) as DOMRect;
      const origCreateRange = document.createRange.bind(document);
      const origGetClientRects = Range.prototype.getClientRects;
      const origGetBoundingClientRect = Range.prototype.getBoundingClientRect;
      Range.prototype.getClientRects = function (this: Range) {
        if (this.startContainer.nodeType === 3) {
          return [
            { left: 140, top: 212, right: 154, bottom: 232, width: 14, height: 20 } as DOMRect,
          ] as unknown as DOMRectList;
        }
        return [] as unknown as DOMRectList;
      };
      Range.prototype.getBoundingClientRect = function (this: Range) {
        if (this.startContainer.nodeType === 3) {
          return {
            left: 140,
            top: 212,
            right: 154,
            bottom: 232,
            width: 14,
            height: 20,
            x: 140,
            y: 212,
          } as DOMRect;
        }
        return { left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0, x: 0, y: 0 } as DOMRect;
      };

      // Focus BEFORE controller.init() to verify getDeepActiveElement(doc) startup focus detection!
      editor.focus();
      expect(document.activeElement).toBe(outerHost);
      expect(document.contains(editor)).toBe(false);
      expect(editor.isConnected).toBe(true);

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: {
          defaultActive: true,
          rescoreDelayMs: 500,
        },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        expect(controller.getStateSnapshot().mode).toBe('active');
        expect(controller.getDebugLogSnapshot().editorTag).toBe('div[role=textbox]');

        // CaretIndicator resolves paragraph padded rect when empty inside Shadow DOM (112, NOT editor 100)
        const emptyCaretRect = getCaretClientRect(editor);
        expect(emptyCaretRect).not.toBeNull();
        expect(emptyCaretRect!.left).toBe(112);
        expect(emptyCaretRect!.top).toBe(210);

        // 1. Type Xiaohe Chinese ("nihc" -> "你好")
        typeString(editor, 'nihc');
        expect(paragraph.textContent).toBe('你好');
        expect(controller.getDebugLogSnapshot().events.some((e) => e.includes('[writeDom]'))).toBe(
          true
        );

        // CaretIndicator resolves exact Text-node range rect inside Shadow DOM after typing
        const caretRect = getCaretClientRect(editor);
        expect(caretRect).not.toBeNull();
        expect(caretRect!.left).toBe(140);
        expect(caretRect!.top).toBe(212);

        // getRangeClientRect resolves non-null rect inside Shadow DOM
        const rangeRect = getRangeClientRect(editor, 0, 1, paragraph);
        expect(rangeRect).not.toBeNull();
        expect(rangeRect!.width).toBe(14);
        expect(rangeRect!.height).toBe(20);

        // 2. Punctuation ("?" -> "？")
        fireKey(editor, '?');
        expect(paragraph.textContent).toBe('你好？');

        // 3. Uncertain segment ("ui" -> "是") injects CSS.highlights style once into innerShadowRoot (and doc.head), NOT outer shadow roots!
        typeString(editor, 'ui');
        expect(paragraph.textContent).toBe('你好？是');
        expect(innerShadowRoot.querySelectorAll('#voidinput-highlight-style').length).toBe(1);
        expect(shadowRoots[0].querySelector('#voidinput-highlight-style')).toBeNull();
        expect(shadowRoots[1].querySelector('#voidinput-highlight-style')).toBeNull();
        expect(document.getElementById('voidinput-highlight-style')).not.toBeNull();
        // Remove '是' and continue with 'womf' -> '我们' (style tag must remain deduplicated!)
        fireKey(editor, 'Backspace');
        fireKey(editor, 'Backspace');
        expect(paragraph.textContent).toBe('你好？');

        // Space + Backspace inside active clause
        typeString(editor, 'womf');
        expect(paragraph.textContent).toBe('你好？我们');
        // Style tag must remain deduplicated (still length 1)
        expect(innerShadowRoot.querySelectorAll('#voidinput-highlight-style').length).toBe(1);

        fireKey(editor, ' ');
        expect(paragraph.textContent).toBe('你好？我们 ');
        typeString(editor, 'react');
        expect(paragraph.textContent).toBe('你好？我们 React');

        // Backspace trims English char cleanly
        fireKey(editor, 'Backspace');
        expect(paragraph.textContent).toBe('你好？我们 reac');

        // 4. ReselectBar via Shift -> ArrowDown preview -> Enter confirm
        fireKey(editor, 'Escape');
        // Put caret right after '好' (offset 2 in '你好？...') and press Shift to open ReselectBar
        const textNode = paragraph.firstChild as Text;
        const atHao = origCreateRange();
        atHao.setStart(textNode, 2);
        atHao.collapse(true);
        srSel.removeAllRanges();
        srSel.addRange(atHao);
        document.dispatchEvent(new Event('selectionchange'));

        fireKey(editor, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        const stateBefore = controller.getReselectBar().getState();
        expect(stateBefore.candidates.length).toBeGreaterThan(1);

        fireKey(editor, 'ArrowDown');
        const stateAfterPage = controller.getReselectBar().getState();
        expect(stateAfterPage.pageIndex).not.toBe(stateBefore.pageIndex);
        expect(stateAfterPage.selectedIndex).not.toBe(stateBefore.selectedIndex);

        const enterEv = fireKey(editor, 'Enter');
        expect(enterEv.defaultPrevented).toBe(true);
        expect(controller.getReselectBar().isVisible()).toBe(false);

        // 5. Select-all (Cmd+A simulation) and replace with Xiaohe "womf" -> "我们"
        const selectAllRange = origCreateRange();
        const curTextNode = paragraph.firstChild as Text;
        selectAllRange.setStart(curTextNode, 0);
        selectAllRange.setEnd(curTextNode, curTextNode.length);
        srSel.removeAllRanges();
        srSel.addRange(selectAllRange);
        document.dispatchEvent(new Event('selectionchange'));

        typeString(editor, 'womf');
        expect(paragraph.textContent).toBe('我们');

        // 6. Focusout retargeted to outerHost while deep active stays inside editor does NOT blur,
        //    whereas moving focus outside clears active focus session cleanly!
        expect(controller.getActiveClause()).not.toBeNull();
        expect(controller.getCaretIndicator().getState().phase).not.toBe('hidden');
        editor.dispatchEvent(
          new FocusEvent('focusout', {
            bubbles: true,
            composed: true,
            relatedTarget: outerHost,
          })
        );
        expect(controller.getStateSnapshot().mode).toBe('active');
        expect(controller.getActiveClause()).not.toBeNull();
        expect(controller.getCaretIndicator().getState().phase).not.toBe('hidden');

        editor.dispatchEvent(
          new FocusEvent('focusout', {
            bubbles: true,
            composed: true,
            relatedTarget: document.body,
          })
        );
        expect(controller.getActiveClause()).toBeNull();
        expect(controller.getCaretIndicator().getState().phase).toBe('hidden');
        expect(fireKey(document.body, 'w').defaultPrevented).toBe(false);

        // Re-focus via focusin composedPath() works too
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        expect(controller.getCaretIndicator().getState().phase).toBe('pulse');
        expect(controller.getDebugLogSnapshot().editorTag).toBe('div[role=textbox]');
      } finally {
        Range.prototype.getClientRects = origGetClientRects;
        Range.prototype.getBoundingClientRect = origGetBoundingClientRect;
        controller.destroy();
      }

      // destroy() cleans up injected ShadowRoot <style> and CSS.highlights cleanly
      expect(innerShadowRoot.querySelector('#voidinput-highlight-style')).toBeNull();
      expect(highlightSets.has('voidinput-uncertain')).toBe(false);
    });

    it('also supports full E2E typing via W3C getComposedRanges({ shadowRoots }) without shadowRoot.getSelection', async () => {
      const { outerHost, shadowRoots, editor, paragraph } = createNestedShadowProseMirror(3);
      const pText = document.createTextNode('');
      paragraph.appendChild(pText);

      let composedRange: Range | null = document.createRange();
      composedRange.setStart(pText, 0);
      composedRange.collapse(true);

      const retargetedDocSel = makeFakeSelection({
        getRange: () => composedRange,
        setRange: (r) => {
          composedRange = r;
        },
        allowAddRange: false,
        retargetTo: outerHost,
        getComposedRangesImpl: (arg?: unknown) => {
          if (!composedRange) return [];
          const passedRoots: ShadowRoot[] =
            arg && typeof arg === 'object' && 'shadowRoots' in arg
              ? ((arg as { shadowRoots?: ShadowRoot[] }).shadowRoots ?? [])
              : [];
          if (passedRoots.includes(shadowRoots[2])) {
            return [
              {
                startContainer: composedRange.startContainer,
                startOffset: composedRange.startOffset,
                endContainer: composedRange.endContainer,
                endOffset: composedRange.endOffset,
                collapsed: composedRange.collapsed,
              } as unknown as StaticRange,
            ];
          }
          return [];
        },
      });
      document.getSelection = () => retargetedDocSel;
      window.getSelection = () => retargetedDocSel;

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));

        typeString(editor, 'nihc?');
        expect(paragraph.textContent).toBe('你好？');

        const caretInfo = EditorAdapter.getTextAndCaret(editor);
        expect(caretInfo).toEqual({ text: '你好？', caretOffset: 3 });

        // CaretIndicator also works cleanly via CaretIndicator class instance
        const indicator = new CaretIndicator();
        indicator.showPulse(editor, 'active', 'pill-dot');
        expect(indicator.getState().phase).toBe('pulse');
        indicator.destroy();
      } finally {
        controller.destroy();
      }
    });

    it('handles single ShadowRoot contentEditable, focusout to sibling inside same ShadowRoot, host bypass attribute, and shadow aria-controls', async () => {
      const { outerHost, innerShadowRoot, editor, paragraph } =
        createNestedShadowProseMirror(1);

      const siblingBtn = document.createElement('button');
      siblingBtn.textContent = 'Toolbar';
      siblingBtn.tabIndex = 0;
      innerShadowRoot.appendChild(siblingBtn);

      let innerRange: Range | null = document.createRange();
      innerRange.setStart(paragraph, 0);
      innerRange.collapse(true);
      const srSel = makeFakeSelection({
        getRange: () => innerRange,
        setRange: (r) => {
          innerRange = r;
        },
      });
      Object.defineProperty(innerShadowRoot, 'getSelection', {
        configurable: true,
        value: () => srSel,
      });
      const retargetedDocSel = makeFakeSelection({
        getRange: () => innerRange,
        setRange: (r) => {
          innerRange = r;
        },
        retargetTo: outerHost,
      });
      document.getSelection = () => retargetedDocSel;
      window.getSelection = () => retargetedDocSel;

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));

        typeString(editor, 'nihc');
        expect(paragraph.textContent).toBe('你好');

        // Moving focus to sibling button inside same ShadowRoot is suppressed at `document` by DOM retargeting,
        // so VoidInput's ShadowRoot capture listener catches focusout cleanly and clears active focus session!
        expect(controller.getActiveClause()).not.toBeNull();
        siblingBtn.focus();
        editor.dispatchEvent(
          new FocusEvent('focusout', {
            bubbles: true,
            composed: true,
            relatedTarget: siblingBtn,
          })
        );
        expect(controller.getActiveClause()).toBeNull();
        expect(controller.getCaretIndicator().getState().phase).toBe('hidden');
        expect(fireKey(siblingBtn, 'w').defaultPrevented).toBe(false);

        // data-voidinput-ignore="true" on outer shadow host bypasses inner editor cleanly
        outerHost.setAttribute('data-voidinput-ignore', 'true');
        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        expect(controller.getStateSnapshot().mode).toBe('bypassed');
        const bypassedKeyEv = fireKey(editor, 'w');
        expect(bypassedKeyEv.defaultPrevented).toBe(false);
        outerHost.removeAttribute('data-voidinput-ignore');

        // Combobox with aria-controls inside the same ShadowRoot prevents ArrowDown hijack when expanded
        editor.setAttribute('role', 'combobox');
        editor.setAttribute('aria-controls', 'shadow-popup');
        const popup = document.createElement('ul');
        popup.id = 'shadow-popup';
        popup.getClientRects = () =>
          [{ left: 0, top: 0, right: 100, bottom: 50, width: 100, height: 50 } as DOMRect] as unknown as DOMRectList;
        innerShadowRoot.appendChild(popup);

        editor.focus();
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        const pText = paragraph.firstChild as Text;
        const caretEnd = document.createRange();
        caretEnd.setStart(pText, pText.length);
        caretEnd.collapse(true);
        srSel.removeAllRanges();
        srSel.addRange(caretEnd);

        fireKey(editor, 'Shift');
        expect(controller.getReselectBar().isVisible()).toBe(true);
        const downEv = fireKey(editor, 'ArrowDown');
        expect(downEv.defaultPrevented).toBe(false);
        fireKey(editor, 'Escape');
      } finally {
        controller.destroy();
      }
    });

    it('does NOT swallow letter or punctuation keystrokes if selection is completely unreadable', async () => {
      const { editor } = createNestedShadowProseMirror(1);

      // Force unreadable selection + non-matching activeElement (e.g. closed/disconnected selection scenario)
      document.getSelection = () =>
        ({
          rangeCount: 0,
          isCollapsed: true,
          anchorNode: null,
          anchorOffset: 0,
          focusNode: null,
          focusOffset: 0,
          getRangeAt: () => {
            throw new RangeError('none');
          },
          removeAllRanges: () => {},
          addRange: () => {},
        }) as unknown as Selection;
      window.getSelection = document.getSelection;

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        // Focus via focusin WITHOUT browser focusing editor (document.activeElement stays document.body)
        editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        expect(EditorAdapter.getTextAndCaret(editor)).toBeNull();

        const letterEv = fireKey(editor, 'n');
        expect(letterEv.defaultPrevented).toBe(false);

        const punctEv = fireKey(editor, '?');
        expect(punctEv.defaultPrevented).toBe(false);
      } finally {
        controller.destroy();
      }
    });

    it('supports <textarea> inside 3-level nested Shadow DOM without redundant focus churn', async () => {
      const outer = document.createElement('app-shell');
      document.body.appendChild(outer);
      const sr1 = outer.attachShadow({ mode: 'open' });
      const mid = document.createElement('form-panel');
      sr1.appendChild(mid);
      const sr2 = mid.attachShadow({ mode: 'open' });
      const inner = document.createElement('field-box');
      sr2.appendChild(inner);
      const sr3 = inner.attachShadow({ mode: 'open' });

      const textarea = document.createElement('textarea');
      sr3.appendChild(textarea);

      textarea.focus();
      expect(getDeepActiveElement(document)).toBe(textarea);
      const focusSpy = vi.spyOn(textarea, 'focus');

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        typeString(textarea, 'womfysreact');
        expect(textarea.value).toBe('我们用 React');
        expect(focusSpy).not.toHaveBeenCalled();
      } finally {
        controller.destroy();
      }
    });

    it('attaches ShadowRoot listener on non-editable focusin and deduplicates nested focusin events', async () => {
      const outer = document.createElement('app-shell');
      document.body.appendChild(outer);
      const sr = outer.attachShadow({ mode: 'open' });
      const sidebarBtn = document.createElement('button');
      sidebarBtn.textContent = 'Sidebar';
      const textarea = document.createElement('textarea');
      sr.appendChild(sidebarBtn);
      sr.appendChild(textarea);

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      const handleFocusSpy = vi.spyOn(
        controller as unknown as { handleElementFocused: (el: HTMLElement) => void },
        'handleElementFocused'
      );

      try {
        await controller.init();

        // 1. Focusing non-editable button inside ShadowRoot attaches capture listener to `sr`.
        sidebarBtn.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        expect(handleFocusSpy).not.toHaveBeenCalled();

        // 2. Non-composed focusin inside `sr` (does NOT reach `document`) still fires via `sr` listener.
        textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: false }));
        expect(handleFocusSpy).toHaveBeenCalledTimes(1);
        expect(handleFocusSpy).toHaveBeenCalledWith(textarea);

        // 3. Composed focusin hits both `sr` and `document`, but is deduplicated to 1 call.
        textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        expect(handleFocusSpy).toHaveBeenCalledTimes(2);
      } finally {
        controller.destroy();
      }
    });

    it('preserves activeElement and clause across Blink transient document.body during focusout from VoidInput UI', async () => {
      const outer = document.createElement('app-shell');
      document.body.appendChild(outer);
      const sr = outer.attachShadow({ mode: 'open' });
      const textarea = document.createElement('textarea');
      sr.appendChild(textarea);

      const controller = new VoidInputController({
        doc: document,
        lexicon,
        settings: { defaultActive: true, rescoreDelayMs: 500 },
        idlePatchWindowMs: 10,
      });

      try {
        await controller.init();
        textarea.focus();
        textarea.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
        typeString(textarea, 'nihk');
        fireKey(textarea, 'Shift');
        expect(controller.getActiveClause()).not.toBeNull();

        // Simulate Blink transient state during focusout: document.activeElement is temporarily
        // document.body while focusout fires on VoidInput UI with retargeted relatedTarget = outer.
        let transientBody = true;
        vi.spyOn(document, 'activeElement', 'get').mockImplementation(() =>
          transientBody ? document.body : outer
        );
        vi.spyOn(sr, 'activeElement', 'get').mockImplementation(() =>
          transientBody ? null : textarea
        );

        const barHost = controller.getReselectBar().getHostElement();
        expect(barHost).not.toBeNull();
        barHost!.dispatchEvent(
          new FocusEvent('focusout', {
            bubbles: true,
            composed: true,
            relatedTarget: outer,
          })
        );

        // Blink finishes updating focused_element_ before microtask drains.
        transientBody = false;
        await Promise.resolve();

        expect(controller.getActiveClause()).not.toBeNull();
        expect(
          (controller as unknown as { activeElement: HTMLElement | null }).activeElement
        ).toBe(textarea);
      } finally {
        controller.destroy();
      }
    });
  });
});

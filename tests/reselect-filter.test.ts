// @vitest-environment jsdom
import { describe, expect, it, beforeEach, afterEach } from 'vitest';
import { JointDecoder } from '../src/core/decoder';
import { filterReselectOptions, getKangxiRadicalId } from '../src/core/reselect-filter';
import { UserLexicon } from '../src/core/user-lexicon';
import { VoidInputController } from '../src/content/controller';
import { RESELECT_GRID_PAGE_SIZE } from '../src/content/reselect-bar';
import lexiconJson from '../src/data/lexicon.generated.json';
import type { LexiconData } from '../src/shared/types';

const realLexicon = lexiconJson as unknown as LexiconData;

function fireKey(
  target: EventTarget,
  key: string,
  extra: Partial<KeyboardEventInit> = {}
): KeyboardEvent {
  const down = new KeyboardEvent('keydown', {
    key,
    code:
      key.length === 1 && /[a-zA-Z]/.test(key)
        ? `Key${key.toUpperCase()}`
        : key === ' '
          ? 'Space'
          : key,
    bubbles: true,
    cancelable: true,
    ...extra,
  });
  target.dispatchEvent(down);
  if (key === 'Shift') {
    target.dispatchEvent(
      new KeyboardEvent('keyup', {
        key: 'Shift',
        code: 'ShiftLeft',
        bubbles: true,
        cancelable: true,
        ...extra,
      })
    );
  }
  return down;
}

function typeString(target: HTMLInputElement | HTMLTextAreaElement, str: string): void {
  for (const ch of str) {
    const ev = fireKey(target, ch, {
      shiftKey: ch >= 'A' && ch <= 'Z',
    });
    if (!ev.defaultPrevented && ch.length === 1) {
      const s = target.selectionStart ?? target.value.length;
      const e = target.selectionEnd ?? s;
      target.value = target.value.slice(0, s) + ch + target.value.slice(e);
      target.setSelectionRange(s + 1, s + 1);
    }
  }
}

function makeCharOptions(decoder: JointDecoder, xiaoheCode: string) {
  const lex = decoder.getLexiconData();
  const entries = lex.chars[xiaoheCode] ?? [];
  return [
    {
      text: xiaoheCode,
      replacementText: xiaoheCode,
      startSegIndex: 0,
      endSegIndex: 0,
      raw: xiaoheCode,
      kind: 'raw' as const,
      learnRaw: xiaoheCode,
      learnText: xiaoheCode,
    },
    ...entries.map(([ch]) => ({
      text: ch,
      replacementText: ch,
      startSegIndex: 0,
      endSegIndex: 0,
      raw: xiaoheCode,
      kind: 'char' as const,
      learnRaw: xiaoheCode,
      learnText: ch,
    })),
  ];
}

describe('Unified Association Phrase + Radical/Component Reselect Filter', () => {
  it('filters by bidirectional association phrase (词首 & 词尾 & 多字词) in Xiaohe', () => {
    const decoder = new JointDecoder(realLexicon);
    const yiOpts = makeCharOptions(decoder, 'yi');

    // 词首: 依赖 -> l / ld
    const yiL = filterReselectOptions(yiOpts, 'yi', 'l', 'xiaohe', realLexicon);
    expect(yiL.slice(0, 9).some((m) => m.text === '依')).toBe(true);

    const yiLd = filterReselectOptions(yiOpts, 'yi', 'ld', 'xiaohe', realLexicon);
    const yiMatch = yiLd.find((m) => m.text === '依');
    expect(yiMatch).toBeDefined();
    expect(yiMatch!.badge).toBe('依赖');
    expect(yiLd.indexOf(yiMatch!)).toBeLessThan(3);

    // 词尾: 博弈 -> bo, 造诣 -> zc
    const yiBo = filterReselectOptions(yiOpts, 'yi', 'bo', 'xiaohe', realLexicon);
    const chessMatch = yiBo.find((m) => m.text === '弈');
    expect(chessMatch).toBeDefined();
    expect(chessMatch!.badge).toBe('博弈');
    expect(yiBo.indexOf(chessMatch!)).toBeLessThan(3);

    const yiZc = filterReselectOptions(yiOpts, 'yi', 'zc', 'xiaohe', realLexicon);
    const attainMatch = yiZc.find((m) => m.text === '诣');
    expect(attainMatch).toBeDefined();
    expect(attainMatch!.badge).toBe('造诣');
    expect(yiZc.indexOf(attainMatch!)).toBeLessThan(4);

    // 多字词精筛: 胰岛素 -> dc / dcs
    const yiDcs = filterReselectOptions(yiOpts, 'yi', 'dcs', 'xiaohe', realLexicon);
    expect(yiDcs[0]?.text).toBe('胰');
    expect(yiDcs[0]?.badge).toBe('胰岛素');

    // 词尾: 判刑 -> pj on xk (xing)
    const xkOpts = makeCharOptions(decoder, 'xk');
    const xkPj = filterReselectOptions(xkOpts, 'xk', 'pj', 'xiaohe', realLexicon);
    expect(xkPj[0]?.text).toBe('刑');
    expect(xkPj[0]?.badge).toBe('判刑');
  });

  it('filters by structural decomposition (立早章, 弓长张, 木子李) and radical (手把 vs 口吧)', () => {
    const decoder = new JointDecoder(realLexicon);
    const zhangOpts = makeCharOptions(decoder, 'vh');

    // 立早章: lizc, liz, and 2-initial shorthand lz
    const zhangLizc = filterReselectOptions(zhangOpts, 'vh', 'lizc', 'xiaohe', realLexicon);
    expect(zhangLizc[0]?.text).toBe('章');
    expect(zhangLizc[0]?.badge).toBe('立早');

    const zhangLz = filterReselectOptions(zhangOpts, 'vh', 'lz', 'xiaohe', realLexicon);
    expect(zhangLz[0]?.text).toBe('章');

    // 弓长张: gsih (gong chang)
    const zhangGsih = filterReselectOptions(zhangOpts, 'vh', 'gsih', 'xiaohe', realLexicon);
    expect(zhangGsih[0]?.text).toBe('张');
    expect(zhangGsih[0]?.badge).toBe('弓长');

    // 把 (手/提手) vs 吧 (口)
    const baOpts = makeCharOptions(decoder, 'ba');
    const baShou = filterReselectOptions(baOpts, 'ba', 'uz', 'xiaohe', realLexicon);
    expect(baShou.some((m) => m.text === '把')).toBe(true);
    expect(baShou.some((m) => m.text === '吧')).toBe(false);

    const baTiShou = filterReselectOptions(baOpts, 'ba', 'tiuz', 'xiaohe', realLexicon);
    expect(baTiShou.some((m) => m.text === '把')).toBe(true);
    expect(baTiShou.some((m) => m.text === '吧')).toBe(false);

    const baKou = filterReselectOptions(baOpts, 'ba', 'kz', 'xiaohe', realLexicon);
    expect(baKou[0]?.text).toBe('吧');
    expect(baKou.some((m) => m.text === '把')).toBe(false);

    // Kangxi radical fallback works for characters beyond etymology table
    expect(getKangxiRadicalId('把')).toBe(64); // 手
    expect(getKangxiRadicalId('吧')).toBe(30); // 口
    expect(getKangxiRadicalId('涉')).toBe(85); // 水
  });

  it('adapts seamlessly to Quanpin (全拼) and Ziranma (自然码) plus UserLexicon phrases', () => {
    const decoder = new JointDecoder(realLexicon);
    const zhangOpts = makeCharOptions(decoder, 'vh');
    const baOpts = makeCharOptions(decoder, 'ba');
    const yiOpts = makeCharOptions(decoder, 'yi');

    // Quanpin: lizao -> 章, gongchang -> 张, shou -> 把 (not 吧), kou -> 吧 (not 把), lai -> 依
    expect(filterReselectOptions(zhangOpts, 'zhang', 'lizao', 'quanpin', realLexicon)[0]?.text).toBe('章');
    expect(filterReselectOptions(zhangOpts, 'zhang', 'gongchang', 'quanpin', realLexicon)[0]?.text).toBe('张');
    const qpShou = filterReselectOptions(baOpts, 'ba', 'shou', 'quanpin', realLexicon);
    expect(qpShou.some((m) => m.text === '把')).toBe(true);
    expect(qpShou.some((m) => m.text === '吧')).toBe(false);
    const qpKou = filterReselectOptions(baOpts, 'ba', 'kou', 'quanpin', realLexicon);
    expect(qpKou[0]?.text).toBe('吧');
    expect(qpKou.some((m) => m.text === '把')).toBe(false);
    expect(filterReselectOptions(yiOpts, 'yi', 'lai', 'quanpin', realLexicon).some((m) => m.text === '依')).toBe(true);

    // Ziranma: ao=k, so 立早 = lizk
    expect(filterReselectOptions(zhangOpts, 'vh', 'lizk', 'zrm', realLexicon)[0]?.text).toBe('章');

    // UserLexicon custom phrase support
    const userLex = new UserLexicon();
    userLex.recordSelection('yiqu', '屹趣');
    const custom = filterReselectOptions(yiOpts, 'yi', 'qu', 'xiaohe', realLexicon, userLex);
    expect(custom.some((m) => m.text === '屹' && m.badge === '屹趣')).toBe(true);
  });
});

describe('Chrome 3x3 Reselect Grid + 1-9 Pick + Direct Filter Integration', () => {
  let controller: VoidInputController;
  let area: HTMLTextAreaElement;

  beforeEach(async () => {
    document.body.innerHTML = '<textarea id="editor"></textarea>';
    area = document.getElementById('editor') as HTMLTextAreaElement;
    controller = new VoidInputController({
      doc: document,
      lexicon: realLexicon,
      settings: { defaultActive: true },
    });
    await controller.init();
    area.focus();
    area.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
  });

  afterEach(() => {
    controller.destroy();
    document.body.innerHTML = '';
  });

  it('displays 9 candidates per page, supports 1-9 direct pick, Tab/=/- paging, and never intercepts digits when closed or ArrowLeft/ArrowRight', () => {
    typeString(area, 'yi');
    expect(area.value).toBe('一');

    // When reselect is closed, digits 1-9 pass straight through untouched
    const closedDigit = fireKey(area, '3');
    expect(closedDigit.defaultPrevented).toBe(false);

    // Open reselect via Shift tap
    area.setSelectionRange(1, 1);
    fireKey(area, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);

    const st0 = bar.getState();
    expect(st0.targetMode).toBe('char');
    expect(st0.pageSize).toBe(RESELECT_GRID_PAGE_SIZE);
    expect(st0.visiblePickOptionIndices).toHaveLength(9);
    expect(st0.pageIndex).toBe(0);

    // ArrowDown flips to page 2 (next 9 candidates) without moving selection, ArrowUp flips back to page 1
    const selectedBeforePage = st0.selectedIndex;
    const valBeforePage = area.value;
    const downEv = fireKey(area, 'ArrowDown');
    expect(downEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(1);
    expect(bar.getState().selectedIndex).toBe(selectedBeforePage);
    expect(area.value).toBe(valBeforePage);
    const page2Picks = bar.getState().visiblePickOptionIndices;
    expect(page2Picks[0]).not.toBe(st0.visiblePickOptionIndices[0]);

    const upEv = fireKey(area, 'ArrowUp');
    expect(upEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(0);
    expect(bar.getState().selectedIndex).toBe(selectedBeforePage);

    fireKey(area, 'ArrowDown');
    expect(bar.getState().pageIndex).toBe(1);

    const eqEv = fireKey(area, '=');
    expect(eqEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(2);

    const minusEv = fireKey(area, '-');
    expect(minusEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(1);

    // Pressing digit '4' directly commits & locks the 4th item on page 2 and closes menu
    const expectedText = st0.candidates[page2Picks[3]];
    const pickEv = fireKey(area, '4');
    expect(pickEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(expectedText);
    expect(controller.getTrackedClauses(area)[0].segments[0].userLocked).toBe(true);

    // Re-open and verify ArrowLeft / ArrowRight are NEVER blocked
    fireKey(area, 'Shift');
    expect(bar.isVisible()).toBe(true);
    const leftEv = fireKey(area, 'ArrowLeft');
    expect(leftEv.defaultPrevented).toBe(false);
    expect(bar.isVisible()).toBe(false);
  });

  it('supports direct-filter mode end-to-end: lizc -> 章, gsih -> 张, kz -> 吧, ld -> 依, plus Backspace & Esc', () => {
    // 1. vh (zhang) -> Shift -> lizc (立早) -> Space -> 章
    typeString(area, 'vh');
    fireKey(area, 'Shift');
    const bar = controller.getReselectBar();
    expect(bar.isVisible()).toBe(true);

    for (const ch of 'lizc') {
      const ev = fireKey(area, ch);
      expect(ev.defaultPrevented).toBe(true);
    }
    expect(bar.getState().filterQuery).toBe('lizc');
    expect(bar.getState().filteredCandidates[0]?.text).toBe('章');
    expect(bar.getState().filteredCandidates[0]?.badge).toBe('立早');

    const confirmSpace = fireKey(area, ' ');
    expect(confirmSpace.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe('章');
    expect(controller.getTrackedClauses(area)[0].segments[0].userLocked).toBe(true);

    // 2. Shift again on 章 -> gsih (弓长) -> Enter -> 张
    fireKey(area, 'Shift');
    expect(bar.isVisible()).toBe(true);
    for (const ch of 'gsih') {
      fireKey(area, ch);
    }
    expect(bar.getState().filteredCandidates[0]?.text).toBe('张');
    const confirmEnter = fireKey(area, 'Enter');
    expect(confirmEnter.defaultPrevented).toBe(true);
    expect(area.value).toBe('张');
    expect(bar.isVisible()).toBe(false);

    // 3. Fresh line: ba -> Shift -> kz (口) -> '1' -> 吧
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'ba');
    fireKey(area, 'Shift');
    for (const ch of 'kz') {
      fireKey(area, ch);
    }
    expect(bar.getState().filteredCandidates[0]?.text).toBe('吧');
    expect(bar.getState().filteredCandidates.some((c) => c.text === '把')).toBe(false);
    fireKey(area, '1');
    expect(area.value).toBe('吧');
    expect(bar.isVisible()).toBe(false);

    // 4. Fresh line: yi -> Shift -> ld (依赖) -> Backspace trims filter, Esc reverts original
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'yi');
    const origYi = area.value;
    fireKey(area, 'Shift');
    fireKey(area, 'l');
    fireKey(area, 'd');
    expect(bar.getState().filterQuery).toBe('ld');
    expect(bar.getState().filteredCandidates.some((c) => c.text === '依')).toBe(true);

    const bs1 = fireKey(area, 'Backspace');
    expect(bs1.defaultPrevented).toBe(true);
    expect(bar.getState().filterQuery).toBe('l');

    const bs2 = fireKey(area, 'Backspace');
    expect(bs2.defaultPrevented).toBe(true);
    expect(bar.getState().filterQuery).toBe('');
    expect(bar.isVisible()).toBe(true);

    fireKey(area, 'Escape');
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origYi);
  });

  it('expands English candidates to 9 in a vertical list with ZH/EN active mode toggle and auto-flips above when near bottom', () => {
    const origAttachShadow = HTMLElement.prototype.attachShadow;
    let capturedShadow: ShadowRoot | null = null;
    HTMLElement.prototype.attachShadow = function (init: ShadowRootInit) {
      const sr = origAttachShadow.call(this, init);
      if (this.getAttribute('data-voidinput-ui') === 'reselect-bar') {
        capturedShadow = sr;
      }
      return sr;
    };

    const origInnerHeight = window.innerHeight;
    try {
      typeString(area, 'le');
      const origZh = area.value;
      area.setSelectionRange(origZh.length, origZh.length);
      fireKey(area, 'Shift');

      const bar = controller.getReselectBar();
      expect(bar.isVisible()).toBe(true);
      expect(capturedShadow).not.toBeNull();

      // Starts in ZH 3x3 grid (Shift auto-selects 2nd candidate) with 9 English options available
      const zhState = bar.getState();
      expect(zhState.activePane).toBe('zh');
      expect(zhState.enCount).toBe(9);
      expect(zhState.selectedIndex).toBe(zhState.enCount + 1);
      expect(capturedShadow!.querySelector('.vi-grid')).not.toBeNull();
      expect(capturedShadow!.querySelector('.vi-en-list')).toBeNull();

      // Tab switches into EN vertical list (#1 at top) without moving selectedIndex or mutating editor text
      const valAtOpen = area.value;
      const tabToEn = fireKey(area, 'Tab');
      expect(tabToEn.defaultPrevented).toBe(true);
      const enState = bar.getState();
      expect(enState.activePane).toBe('en');
      expect(enState.selectedIndex).toBe(zhState.selectedIndex);
      expect(area.value).toBe(valAtOpen);
      expect(enState.visiblePickOptionIndices).toHaveLength(9);
      expect(enState.visiblePickOptionIndices[0]).toBe(enState.enCount - 1);
      expect(capturedShadow!.querySelector('.vi-en-list')).not.toBeNull();
      expect(capturedShadow!.querySelector('.vi-grid')).toBeNull();

      // ArrowUp / ArrowDown in EN pane do NOT move selectedIndex or switch back to ZH
      fireKey(area, 'ArrowDown');
      expect(bar.getState().activePane).toBe('en');
      expect(bar.getState().selectedIndex).toBe(zhState.selectedIndex);
      expect(area.value).toBe(valAtOpen);
      fireKey(area, 'ArrowUp');
      expect(bar.getState().activePane).toBe('en');
      expect(bar.getState().selectedIndex).toBe(zhState.selectedIndex);
      expect(area.value).toBe(valAtOpen);

      // Tab toggles back to ZH 3x3 grid without mutating editor text
      const tabToZh = fireKey(area, 'Tab');
      expect(tabToZh.defaultPrevented).toBe(true);
      expect(bar.getState().activePane).toBe('zh');
      expect(area.value).toBe(valAtOpen);
      expect(capturedShadow!.querySelector('.vi-grid')).not.toBeNull();

      // Mouse click on EN tab toggles back to EN vertical list, then pressing '2' commits #2
      const enTab = capturedShadow!.querySelector('.vi-tab[data-pane="en"]') as HTMLElement;
      expect(enTab).not.toBeNull();
      enTab.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
      expect(bar.getState().activePane).toBe('en');
      const expectedEn2 = enState.candidates[enState.visiblePickOptionIndices[1]];

      // Test vertical auto-flip near bottom vs near top
      Object.defineProperty(window, 'innerHeight', { value: 768, configurable: true });
      const barEl = capturedShadow!.querySelector('.vi-bar') as HTMLElement;
      bar.updatePosition({
        left: 200,
        right: 220,
        top: 720,
        bottom: 742,
        width: 20,
        height: 22,
        x: 200,
        y: 720,
        toJSON: () => ({}),
      } as DOMRect);
      expect(bar.getState().placement).toBe('above');
      expect(barEl.getAttribute('data-placement')).toBe('above');
      expect(Number.parseInt(barEl.style.top, 10)).toBeLessThan(720);

      bar.updatePosition({
        left: 200,
        right: 220,
        top: 100,
        bottom: 122,
        width: 20,
        height: 22,
        x: 200,
        y: 100,
        toJSON: () => ({}),
      } as DOMRect);
      expect(bar.getState().placement).toBe('below');
      expect(barEl.getAttribute('data-placement')).toBe('below');

      const pickEv = fireKey(area, '2');
      expect(pickEv.defaultPrevented).toBe(true);
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(expectedEn2);
      expect(controller.getTrackedClauses(area)[0].segments[0].userLocked).toBe(true);

      // Word/drum mode also flips above when anchored near the viewport bottom
      bar.show({
        element: area,
        segment: {
          id: 'w0',
          raw: 'test',
          text: 'test',
          alternatives: ['test', 'Test', 'text'],
          selectedIndex: 0,
          confidence: 1,
          spaceBefore: false,
          uncertain: false,
          userLocked: false,
          lang: 'en',
        },
        targetMode: 'word',
        isMultiline: true,
        rect: {
          left: 200,
          right: 240,
          top: 725,
          bottom: 747,
          width: 40,
          height: 22,
          x: 200,
          y: 725,
          toJSON: () => ({}),
        } as DOMRect,
      });
      expect(bar.getState().placement).toBe('above');
      expect(Number.parseInt(barEl.style.top, 10)).toBeLessThan(725);

      // Short viewport: drum mode above placement allows negative top rather than clamping over rect
      Object.defineProperty(window, 'innerHeight', { value: 220, configurable: true });
      bar.updatePosition({
        left: 200,
        right: 240,
        top: 130,
        bottom: 150,
        width: 40,
        height: 20,
        x: 200,
        y: 130,
        toJSON: () => ({}),
      } as DOMRect);
      expect(bar.getState().placement).toBe('above');
      expect(Number.parseInt(barEl.style.top, 10)).toBeLessThan(0);
      bar.hide();

      // Filtered footer pager click stays synced with controller.activeFilteredIndex & Space commits Page-2 item
      Object.defineProperty(window, 'innerHeight', { value: 768, configurable: true });
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'yi');
      fireKey(area, 'Shift');
      fireKey(area, 'l');
      const filtSt0 = bar.getState();
      expect(filtSt0.filteredCandidates.length).toBeGreaterThan(9);
      const expectedPage2First = filtSt0.filteredCandidates[9].text;
      const footerPager = capturedShadow!.querySelector('.vi-panel .vi-meta') as HTMLElement;
      expect(footerPager).not.toBeNull();
      footerPager.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true }));
      expect(bar.getState().pageIndex).toBe(1);
      expect(bar.getState().activeFilteredIndex).toBe(9);
      fireKey(area, ' ');
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(expectedPage2First);

      // Touch tap on EN tab switches pane (not swallowed by barEl touchstart preventDefault)
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'le');
      fireKey(area, 'Shift');
      expect(bar.getState().activePane).toBe('zh');
      const enTabTouch = capturedShadow!.querySelector('.vi-tab[data-pane="en"]') as HTMLElement;
      const makeTouchEv = (type: string) => {
        const ev = new Event(type, { bubbles: true, cancelable: true }) as unknown as TouchEvent;
        Object.defineProperty(ev, 'touches', { value: type === 'touchend' ? [] : [{ clientY: 100 }] });
        Object.defineProperty(ev, 'changedTouches', { value: [{ clientY: 100 }] });
        return ev;
      };
      enTabTouch.dispatchEvent(makeTouchEv('touchstart'));
      enTabTouch.dispatchEvent(makeTouchEv('touchend'));
      expect(bar.getState().activePane).toBe('en');
      fireKey(area, 'Escape');
    } finally {
      Object.defineProperty(window, 'innerHeight', { value: origInnerHeight, configurable: true });
      HTMLElement.prototype.attachShadow = origAttachShadow;
    }
  });

  it('guards Enter/Space/a-z against hidden-pane commits and accidental Enter form submit after Tab or ArrowDown', () => {
    const bar = controller.getReselectBar();

    // 1. Alt+Space -> Tab (EN) -> Enter: swallows Enter and keeps original text
    typeString(area, 'womf');
    const origWomf = area.value;
    area.setSelectionRange(origWomf.length, origWomf.length);
    fireKey(area, ' ', { altKey: true });
    expect(bar.isVisible()).toBe(true);
    fireKey(area, 'Tab');
    expect(bar.getState().activePane).toBe('en');
    const enterAfterTab = fireKey(area, 'Enter');
    expect(enterAfterTab.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origWomf);

    // 2. Alt+Space -> ArrowDown (page 2) -> Enter: swallows Enter and keeps original text
    area.setSelectionRange(origWomf.length, origWomf.length);
    fireKey(area, ' ', { altKey: true });
    expect(bar.isVisible()).toBe(true);
    fireKey(area, 'ArrowDown');
    expect(bar.getState().pageIndex).toBe(1);
    const enterAfterPage = fireKey(area, 'Enter');
    expect(enterAfterPage.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origWomf);

    // 3. Shift (auto-selects ZH #2) -> Tab (EN) -> Enter reverts hidden ZH #2 instead of locking it
    area.value = '';
    area.setSelectionRange(0, 0);
    typeString(area, 'le');
    const origLe = area.value;
    area.setSelectionRange(origLe.length, origLe.length);
    fireKey(area, 'Shift');
    expect(area.value).not.toBe(origLe);
    fireKey(area, 'Tab');
    expect(bar.getState().activePane).toBe('en');
    const enterMismatch = fireKey(area, 'Enter');
    expect(enterMismatch.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origLe);
    expect(controller.getTrackedClauses(area)[0]?.segments[0]?.userLocked).toBe(false);

    // 4. Shift -> Tab (EN) -> Space reverts hidden ZH #2 and swallows Space
    area.setSelectionRange(origLe.length, origLe.length);
    fireKey(area, 'Shift');
    expect(area.value).not.toBe(origLe);
    fireKey(area, 'Tab');
    const spaceMismatch = fireKey(area, ' ');
    expect(spaceMismatch.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origLe);

    // 5. Shift -> Tab (EN) -> 'a' skips Chinese direct filter, reverts hidden ZH #2, and streams 'a'
    area.setSelectionRange(origLe.length, origLe.length);
    fireKey(area, 'Shift');
    expect(area.value).not.toBe(origLe);
    fireKey(area, 'Tab');
    expect(bar.getState().activePane).toBe('en');
    const letterEv = fireKey(area, 'a');
    expect(letterEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(bar.getState().filterQuery).toBe('');
    expect(area.value.startsWith(origLe)).toBe(true);
    expect(area.value.length).toBeGreaterThan(origLe.length);
  });
});

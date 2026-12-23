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
    expect(st0.pageSize).toBe(10);
    expect(st0.visiblePickOptionIndices).toHaveLength(10);
    expect(st0.pageIndex).toBe(0);

    // ArrowDown shifts the sliding tape to page 2 (10 items) and immediately selects item 1 of page 2
    const downEv = fireKey(area, 'ArrowDown');
    expect(downEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(1);
    const page2Picks = bar.getState().visiblePickOptionIndices;
    expect(page2Picks[0]).not.toBe(st0.visiblePickOptionIndices[0]);
    expect(bar.getState().selectedIndex).toBe(page2Picks[0]);
    expect(area.value).toBe(st0.candidates[page2Picks[0]]);

    // ArrowUp shifts back to page 1 and selects item 1 of page 1
    const upEv = fireKey(area, 'ArrowUp');
    expect(upEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(0);
    expect(bar.getState().selectedIndex).toBe(st0.visiblePickOptionIndices[0]);

    fireKey(area, 'ArrowDown');
    expect(bar.getState().pageIndex).toBe(1);

    const eqEv = fireKey(area, '=');
    expect(eqEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(2);

    const minusEv = fireKey(area, '-');
    expect(minusEv.defaultPrevented).toBe(true);
    expect(bar.getState().pageIndex).toBe(1);

    // Pressing digit '0' directly commits & locks the 10th item on page 2 (if present) or '4'
    const pickSlot = page2Picks.length === 10 ? 9 : 3;
    const pickKey = pickSlot === 9 ? '0' : '4';
    const expectedText = st0.candidates[page2Picks[pickSlot]];
    const pickEv = fireKey(area, pickKey);
    expect(pickEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(expectedText);
    expect(controller.getTrackedClauses(area)[0].segments[0].userLocked).toBe(true);

    // Re-open: ArrowLeft / ArrowRight step candidates while open (never leak caret move);
    // once closed, ArrowLeft / ArrowRight pass through untouched!
    fireKey(area, 'Shift');
    expect(bar.isVisible()).toBe(true);
    const beforeStepIdx = bar.getState().selectedIndex;
    const leftEv = fireKey(area, 'ArrowLeft');
    expect(leftEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(true);
    expect(bar.getState().selectedIndex).toBe(beforeStepIdx - 1);
    const rightEv = fireKey(area, 'ArrowRight');
    expect(rightEv.defaultPrevented).toBe(true);
    expect(bar.getState().selectedIndex).toBe(beforeStepIdx);
    fireKey(area, 'Escape');
    expect(bar.isVisible()).toBe(false);
    const closedLeft = fireKey(area, 'ArrowLeft');
    expect(closedLeft.defaultPrevented).toBe(false);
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

  it('slides EN rows (1 per row) above 10-per-row ZH tape, shifts ZH page 1 upward on ArrowDown, resets to filtered page 1, and auto-flips above', () => {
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
      typeString(area, 'yi');
      const origZh = area.value;
      area.setSelectionRange(origZh.length, origZh.length);
      fireKey(area, 'Shift');

      const bar = controller.getReselectBar();
      expect(bar.isVisible()).toBe(true);
      expect(capturedShadow).not.toBeNull();

      // Starts on ZH row 0 (10 items horizontal) with EN 1-per-row pills stacked in upper tape
      const st0 = bar.getState();
      expect(st0.activePane).toBe('zh');
      expect(st0.enCount).toBeGreaterThan(0);
      expect(st0.selectedIndex).toBe(st0.enCount + 1);
      expect(st0.visiblePickOptionIndices).toHaveLength(10);
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-en-row').length).toBeGreaterThan(0);
      expect(capturedShadow!.querySelector('.vi-tape-row[data-active="true"]')).not.toBeNull();
      expect(capturedShadow!.querySelectorAll('.vi-tape-row[data-active="true"] .vi-tape-cell')).toHaveLength(10);

      // ArrowDown shifts the whole tape UP 1 row:
      // ZH row 0 moves into .vi-tape-upper above the center anchor, pushing EN rows up by 1 row
      const enCountBeforeDown = capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-en-row').length;
      fireKey(area, 'ArrowDown');
      expect(bar.getState().pageIndex).toBe(1);
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-row[data-kind="zh"]')).toHaveLength(1);
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-en-row').length).toBe(
        Math.max(0, enCountBeforeDown - 1)
      );

      // Keep pressing ArrowDown until EN rows are completely pushed out of the upper tape
      for (let i = 0; i < 6; i++) {
        fireKey(area, 'ArrowDown');
      }
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-en-row')).toHaveLength(0);

      // Typing a Chinese filter key resets cleanly to filtered ZH row 0 (page 1, no EN rows)
      fireKey(area, 'l');
      const filtSt = bar.getState();
      expect(filtSt.filterQuery).toBe('l');
      expect(filtSt.pageIndex).toBe(0);
      expect(capturedShadow!.querySelector('.vi-filter-pill')).not.toBeNull();
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-en-row')).toHaveLength(0);
      expect(capturedShadow!.querySelectorAll('.vi-tape-upper .vi-tape-row')).toHaveLength(0);

      // ArrowRight / ArrowDown navigate filtered results with live preview
      if (filtSt.filteredCandidates.length > 1) {
        fireKey(area, 'ArrowRight');
        expect(bar.getState().activeFilteredIndex).toBe(1);
        expect(area.value).toBe(filtSt.filteredCandidates[1].text);
      }

      // Backspace clears filter back to unfiltered EN+ZH tape; Esc reverts original text
      fireKey(area, 'Backspace');
      expect(bar.getState().filterQuery).toBe('');
      fireKey(area, 'Escape');
      expect(area.value).toBe(origZh);

      // ArrowUp from ZH row 0 steps up into the #1 EN row (1 word per row) and live-previews it
      area.setSelectionRange(origZh.length, origZh.length);
      fireKey(area, ' ', { altKey: true });
      const upToEn = fireKey(area, 'ArrowUp');
      expect(upToEn.defaultPrevented).toBe(true);
      const enSt = bar.getState();
      expect(enSt.activePane).toBe('en');
      expect(enSt.selectedIndex).toBe(enSt.enCount - 1);
      expect(enSt.visiblePickOptionIndices).toHaveLength(0);
      expect(area.value).toBe(enSt.candidates[enSt.enCount - 1]);

      // Confirm EN word with Shift tap
      const chosenEn = area.value;
      fireKey(area, 'Shift');
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(chosenEn);
      expect(controller.getTrackedClauses(area)[0].segments[0].userLocked).toBe(true);

      // Re-open on English token -> focus automatically starts on EN row
      area.setSelectionRange(chosenEn.length, chosenEn.length);
      fireKey(area, ' ', { altKey: true });
      expect(bar.isVisible()).toBe(true);
      expect(bar.getState().activePane).toBe('en');

      // Typing a-z while on an EN row commits EN and streams the letter instead of Chinese filter
      const letterInEn = fireKey(area, 'a');
      expect(letterInEn.defaultPrevented).toBe(true);
      expect(bar.isVisible()).toBe(false);
      expect(bar.getState().filterQuery).toBe('');
      expect(area.value.startsWith(chosenEn)).toBe(true);
      const emittedTail = area.value.slice(chosenEn.length);
      expect(emittedTail.length > 0 || controller.getActiveClause()?.ghostKey === 'a').toBe(true);

      // Alt+Space confirms highlighted filtered match (not stale pre-filter candidate)
      fireKey(area, 'Enter');
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'yi');
      fireKey(area, 'Shift');
      fireKey(area, 'l');
      fireKey(area, 'd');
      const topFilterText = bar.getState().filteredCandidates[0]?.text;
      expect(topFilterText).toBeTruthy();
      const altSpaceEv = fireKey(area, ' ', { altKey: true });
      expect(altSpaceEv.defaultPrevented).toBe(true);
      expect(bar.isVisible()).toBe(false);
      expect(area.value).toBe(topFilterText);

      // Shift+ArrowLeft and Alt+ArrowRight are NOT swallowed while tape is open
      area.setSelectionRange(area.value.length, area.value.length);
      fireKey(area, 'Shift');
      expect(bar.isVisible()).toBe(true);
      const shiftLeftEv = fireKey(area, 'ArrowLeft', { shiftKey: true });
      expect(shiftLeftEv.defaultPrevented).toBe(false);
      expect(bar.isVisible()).toBe(false);

      area.setSelectionRange(area.value.length, area.value.length);
      fireKey(area, 'Shift');
      expect(bar.isVisible()).toBe(true);
      const altRightEv = fireKey(area, 'ArrowRight', { altKey: true });
      expect(altRightEv.defaultPrevented).toBe(false);
      expect(bar.isVisible()).toBe(false);

      // Auto-flip above when anchored near viewport bottom vs below near top
      area.value = '';
      area.setSelectionRange(0, 0);
      typeString(area, 'le');
      fireKey(area, 'Shift');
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
      fireKey(area, 'Escape');
    } finally {
      Object.defineProperty(window, 'innerHeight', { value: origInnerHeight, configurable: true });
      HTMLElement.prototype.attachShadow = origAttachShadow;
    }
  });

  it('confirms and swallows Enter/Space/Shift while sliding tape is open (never leaks form submit or stray space)', () => {
    const bar = controller.getReselectBar();
    typeString(area, 'womf');
    const origWomf = area.value;

    // Alt+Space -> Enter swallows Enter and keeps text
    area.setSelectionRange(origWomf.length, origWomf.length);
    fireKey(area, ' ', { altKey: true });
    expect(bar.isVisible()).toBe(true);
    const enterEv = fireKey(area, 'Enter');
    expect(enterEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origWomf);

    // Alt+Space -> Space swallows Space and keeps text
    area.setSelectionRange(origWomf.length, origWomf.length);
    fireKey(area, ' ', { altKey: true });
    const spaceEv = fireKey(area, ' ');
    expect(spaceEv.defaultPrevented).toBe(true);
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(origWomf);

    // Shift -> ArrowRight -> Shift confirms the newly previewed candidate and locks it
    area.setSelectionRange(origWomf.length, origWomf.length);
    fireKey(area, 'Shift');
    fireKey(area, 'ArrowRight');
    const expected = area.value;
    expect(expected).not.toBe(origWomf);
    fireKey(area, 'Shift');
    expect(bar.isVisible()).toBe(false);
    expect(area.value).toBe(expected);
  });
});

// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import lexiconJson from '../src/data/lexicon.generated.json';
import {
  applySpanPatchesToRequest,
  buildOpenJevSpanRequest,
  parseOpenJevSpanResponse,
} from '../src/ai/openjev';
import { VoidInputController } from '../src/content/controller';
import { EditorAdapter } from '../src/content/editor-adapter';
import { JointDecoder, renderSegmentsWithSpans, type ClauseToken } from '../src/core/decoder';
import { UserLexicon } from '../src/core/user-lexicon';
import { expandSingleXiaoheKey, findValidOneDropPositions } from '../src/core/xiaohe';
import type { DecodedSegment, LexiconData, RescoreRequest, RescoreResponse } from '../src/shared/types';

function loadFullLexicon(): LexiconData {
  return lexiconJson as unknown as LexiconData;
}

function tokenizeWord(raw: string): ClauseToken[] {
  return [{ kind: 'word', raw }];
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
    ...opts,
  });
  target.dispatchEvent(ev);
  target.dispatchEvent(
    new KeyboardEvent('keyup', {
      key,
      bubbles: true,
      cancelable: true,
      ...opts,
    })
  );
  return ev;
}

function typeString(target: HTMLElement, keys: string): void {
  for (const ch of keys) {
    fireKey(target, ch, { shiftKey: ch >= 'A' && ch <= 'Z' });
  }
}

describe('Single Dropped-Key (1-Drop) Xiaohe Recovery — Unit & Lattice', () => {
  const lexicon = loadFullLexicon();

  it('expands single surviving Xiaohe keys with canonicalized zero-initial aliases and finds valid drop positions', () => {
    const fCodes = expandSingleXiaoheKey('f');
    expect(fCodes).toContain('mf');
    expect(fCodes).toContain('fa');
    expect(fCodes).toContain('fu');

    const jCodes = expandSingleXiaoheKey('j');
    expect(jCodes).toContain('an');
    expect(jCodes).not.toContain('aj');

    // Phase-preserving detection even when shifted 2-char pairs have no illegal pair
    expect(findValidOneDropPositions('wofjbtmquceui')).toContain(1); // drop m in womf
    expect(findValidOneDropPositions('lmhesyb')).toContain(2); // drop o in so (联合索引)
    expect(findValidOneDropPositions('bjbfitule')).toContain(2); // drop s in is (版本冲突了)
    expect(findValidOneDropPositions('jtmquceui')).toContain(0); // edge drop at index 0 (今天去测试)
    expect(findValidOneDropPositions('wo')).toEqual([]);
    expect(findValidOneDropPositions('womf')).toEqual([]);
    expect(findValidOneDropPositions('wom1f')).toEqual([]);
  });

  it('decodes completed (!isTrailing) odd-length Chinese clauses across initial, middle, and final drops while preserving physical raw slices', () => {
    const decoder = new JointDecoder(lexicon);

    // Dropped final 'm' in womf -> 我们今天去测试 (1-drop + clean phrases)
    const segs1 = decoder.decodeClause(tokenizeWord('wofjbtmquceui'), { finalizeTrailing: true });
    expect(segs1.map((s) => s.raw).join('')).toBe('wofjbtmquceui');
    expect(renderSegmentsWithSpans(segs1).text).toBe('我们今天去测试');
    const dropSeg1 = segs1.find((s) => s.isOneDrop);
    expect(dropSeg1).toBeDefined();
    expect(dropSeg1?.raw).toBe('wof');
    expect(dropSeg1?.canonicalRaw).toBe('womf');
    expect(dropSeg1?.uncertain).toBe(true);
    expect(dropSeg1?.oneDropWindow).toBeDefined();
    expect(dropSeg1?.oneDropWindow?.candidates.length).toBeLessThanOrEqual(16);

    // Dropped initial 'b' at start of clause ('jtm' for 'jbtm') -> 今天去测试
    const segsEdge = decoder.decodeClause(tokenizeWord('jtmquceui'), { finalizeTrailing: true });
    expect(segsEdge.map((s) => s.raw).join('')).toBe('jtmquceui');
    expect(renderSegmentsWithSpans(segsEdge).text).toBe('今天去测试');
    expect(segsEdge.some((s) => s.isOneDrop && s.raw === 'jtm' && s.canonicalRaw === 'jbtm')).toBe(
      true
    );

    // Dropped initial inside phrase ('lmhesyb' -> 联合死因 with 联合索引 in Top-16 non-slicing window)
    const segsInit = decoder.decodeClause(tokenizeWord('lmhesyb'), { finalizeTrailing: true });
    expect(segsInit.map((s) => s.raw).join('')).toBe('lmhesyb');
    const winInit = segsInit.find((s) => s.oneDropWindow)?.oneDropWindow;
    expect(winInit?.windowRaw).toBe('lmhesyb');
    expect(winInit?.candidates.some((c) => c.text === '联合索引')).toBe(true);

    // Every candidate breakdown sums back to the exact physical windowRaw
    for (const cand of winInit?.candidates ?? []) {
      expect(cand.segments.map((s) => s.raw).join('')).toBe(winInit?.windowRaw);
    }

    // Punctuation-terminated token naturally has isTrailing=false without finalizeTrailing
    const segsPunct = decoder.decodeClause([
      { kind: 'word', raw: 'bjbfitule' },
      { kind: 'punct', raw: '.' },
    ]);
    expect(segsPunct.map((s) => (s.lang === 'punct' ? '' : s.raw)).join('')).toBe('bjbfitule');
    const winConf = segsPunct.find((s) => s.oneDropWindow)?.oneDropWindow;
    expect(winConf?.candidates.some((c) => c.text === '版本冲突了')).toBe(true);
  });

  it('NEVER triggers 1-drop prematurely while mid-typing (isTrailing === true)', () => {
    const decoder = new JointDecoder(lexicon);

    const midWom = decoder.decodeClause(tokenizeWord('wom'));
    expect(midWom.some((s) => s.isOneDrop)).toBe(false);
    expect(renderSegmentsWithSpans(midWom).text).toBe('wom');

    const midGeg = decoder.decodeClause(tokenizeWord('womfjbg'));
    expect(midGeg.some((s) => s.isOneDrop)).toBe(false);

    const midWofjb = decoder.decodeClause(tokenizeWord('wofjb'));
    expect(midWofjb.some((s) => s.isOneDrop)).toBe(false);
    expect(renderSegmentsWithSpans(midWofjb).text).toBe('我反b');

    const midLong = decoder.decodeClause(tokenizeWord('wofjbtmqu'));
    expect(midLong.some((s) => s.isOneDrop)).toBe(false);
  });

  it('protects exact, morphological, compound, spaced, and edit-1/2 typo English tokens and includes raw_ascii for ambiguous OOV words', () => {
    const decoder = new JointDecoder(lexicon);

    const protectedEnTokens = [
      'tests',
      'python ',
      'debug',
      'reprovision',
      'misallocation',
      'recomputed',
      'codepaths',
      'langgraph',
      'datatypes',
      'fastapi',
      'typesafe',
      'helop',
      'javascrpt',
      'configuraton',
      'deerror',
      'debuild',
    ];
    for (const raw of protectedEnTokens) {
      const trimmed = raw.trim();
      const segs = decoder.decodeClause(tokenizeWord(trimmed), { finalizeTrailing: true });
      expect(segs.some((s) => s.isOneDrop), `unexpected 1-drop on ${trimmed}`).toBe(false);
      if (trimmed === 'deerror') {
        expect(renderSegmentsWithSpans(segs).text).toBe('的 error');
      } else if (trimmed === 'debuild') {
        expect(renderSegmentsWithSpans(segs).text).toBe('的 build');
      } else if (!['helop', 'javascrpt', 'configuraton'].includes(trimmed)) {
        expect(renderSegmentsWithSpans(segs).text.toLowerCase()).toBe(trimmed);
      }
    }

    // Preceded by English + Space stays English offline even for jujutsu
    const spacedEn = decoder.decodeClause([
      { kind: 'word', raw: 'we' },
      { kind: 'space', raw: ' ' },
      { kind: 'word', raw: 'use' },
      { kind: 'space', raw: ' ' },
      { kind: 'word', raw: 'jujutsu' },
    ], { finalizeTrailing: true });
    expect(spacedEn.some((s) => s.isOneDrop)).toBe(false);
    expect(renderSegmentsWithSpans(spacedEn).text).toBe('we use jujutsu');

    // Coding glue delimiters keep ASCII intact
    const kebabSegs = decoder.decodeClause([
      { kind: 'word', raw: 'jujutsu' },
      { kind: 'punct', raw: '-' },
      { kind: 'word', raw: 'foo' },
    ]);
    expect(kebabSegs.some((s) => s.isOneDrop)).toBe(false);
    expect(renderSegmentsWithSpans(kebabSegs).text).toBe('jujutsu-foo');

    // Ambiguous standalone OOV word like jujutsu includes raw 'jujutsu' in Pass-1 span candidates
    const jujutsuSegs = decoder.decodeClause(tokenizeWord('jujutsu'), { finalizeTrailing: true });
    const dropSeg = jujutsuSegs.find((s) => s.oneDropWindow);
    expect(dropSeg).toBeDefined();
    expect(dropSeg?.oneDropWindow?.dpAvgPerChar).toBeLessThan(-2.2);
    expect(dropSeg?.oneDropWindow?.coversWholeToken).toBe(true);
    expect(dropSeg?.oneDropWindow?.candidates.some((c) => c.text === 'jujutsu')).toBe(true);

    const spans = decoder.buildChineseSpanCandidates(jujutsuSegs);
    expect(spans).toHaveLength(1);
    expect(spans[0].isOneDropSpan).toBe(true);
    expect(spans[0].alternatives).toContain('jujutsu');
    expect(spans[0].alternatives.length).toBeLessThanOrEqual(16);

    // parseOpenJevSpanResponse allows Pass 1 to revert jujutsu without 0.80 breaksDictPhrase block
    const req: RescoreRequest = {
      requestId: 'r1',
      pageSummary: '',
      domainKind: 'generic',
      leftContext: '',
      segments: jujutsuSegs.map((s) => ({
        id: s.id,
        raw: s.raw,
        text: s.text,
        alternatives: s.alternatives,
        uncertain: s.uncertain,
        userLocked: false,
        lang: s.lang,
        isOneDrop: s.isOneDrop,
        canonicalRaw: s.canonicalRaw,
      })),
      spanCandidates: spans,
      settings: { aiBackend: 'openjev', ollamaUrl: '', ollamaModel: '' },
    };
    const spanPayload = buildOpenJevSpanRequest(req, 'qwen3-1.7b');
    expect(spanPayload?.questions[spans[0].spanId].options).toContain('jujutsu');

    const spanPatches = parseOpenJevSpanResponse(
      {
        answers: {
          [spans[0].spanId]: {
            answer: 'jujutsu',
            confidence: 0.72,
            probabilities: { [spans[0].currentText]: 0.05, jujutsu: 0.72 },
          },
        },
      },
      req,
      0.55
    );
    expect(spanPatches).toHaveLength(1);
    expect(spanPatches![0].newText).toBe('jujutsu');

    const applied = applySpanPatchesToRequest(req, spanPatches!);
    expect(applied?.nextReq.segments).toHaveLength(1);
    expect(applied?.nextReq.segments[0].lang).toBe('en');
    expect(applied?.nextReq.segments[0].text).toBe('jujutsu');
  });

  it('builds ReselectBar options for 1-drop segments safely without slicing odd raw, and prevents UserLexicon pollution while learning raw_ascii reverts', () => {
    const ulex = new UserLexicon();
    const decoder = new JointDecoder(lexicon, ulex);

    const segs = decoder.decodeClause(tokenizeWord('lmhesyb'), { finalizeTrailing: true });
    expect(segs.length).toBe(2); // 联合(lmhe) + 死因(syb/siyb*)
    const slot = decoder.getSlotMachineCandidatesForClause(segs, 1, 2, {
      startSegIndex: 0,
      endSegIndex: 1,
      raw: 'lmhesyb',
    });

    expect(slot.options[slot.centerIndex - 1]?.text).toBe('lmhesyb');
    expect(slot.options[slot.centerIndex - 1]?.detail).toBe('整词原文');
    const lowerTexts = slot.options.slice(slot.centerIndex + 1).map((o) => o.text);
    expect(lowerTexts).toContain('联合索引');
    for (const opt of slot.options.slice(slot.centerIndex + 1)) {
      expect(opt.learnRaw).toBe('');
      expect(opt.learnText).toBe('');
    }

    // Even if userLocked was manually set on a 1-drop Chinese edit, UserLexicon must NOT learn odd raw 'syb'
    const editedZh = segs.map((s) => ({ ...s }));
    editedZh[1].text = '索引';
    editedZh[1].userLocked = true;
    const learnedZh = decoder.extractLearnedWordsFromEditedClause(
      editedZh,
      segs.map((s) => ({ raw: s.raw, text: s.text, lang: s.lang }))
    );
    expect(learnedZh.toLearn.some((item) => item.raw === 'syb' || item.raw === 'lmhesyb')).toBe(
      false
    );

    // Conversely, reverting 'jujutsu' via 整词原文 DOES learn jujutsu -> jujutsu as English
    const jSegs = decoder.decodeClause(tokenizeWord('jujutsu'), { finalizeTrailing: true });
    const jSlot = decoder.getSlotMachineCandidatesForClause(jSegs, 1, 1, {
      startSegIndex: 0,
      endSegIndex: 1,
      raw: 'jujutsu',
    });
    const wholeEnOpt = jSlot.options[jSlot.centerIndex - 1];
    expect(wholeEnOpt.text).toBe('jujutsu');
    expect(wholeEnOpt.learnRaw).toBe('jujutsu');
    expect(wholeEnOpt.learnText).toBe('jujutsu');

    const editedEn = [
      {
        ...jSegs[0],
        raw: wholeEnOpt.raw,
        text: 'jujutsu',
        lang: 'en' as const,
        userLocked: true,
        isOneDrop: undefined,
        canonicalRaw: undefined,
        oneDropWindow: undefined,
      },
    ];
    const learnedEn = decoder.extractLearnedWordsFromEditedClause(
      editedEn,
      jSegs.map((s) => ({ raw: s.raw, text: s.text, lang: s.lang }))
    );
    expect(learnedEn.toLearn).toContainEqual(
      expect.objectContaining({ raw: 'jujutsu', text: 'jujutsu', prevText: undefined })
    );
    ulex.recordSelection('jujutsu', 'jujutsu');

    const afterLearn = decoder.decodeClause(tokenizeWord('jujutsu'), { finalizeTrailing: true });
    expect(afterLearn.some((s) => s.isOneDrop)).toBe(false);
    expect(renderSegmentsWithSpans(afterLearn).text).toBe('jujutsu');
  });
});

describe('Single Dropped-Key (1-Drop) Controller + Mocked OpenJev E2E', () => {
  const lexicon = loadFullLexicon();
  let controller: VoidInputController;
  let customTransport: ((req: RescoreRequest) => Promise<RescoreResponse>) | undefined;

  beforeEach(async () => {
    document.body.innerHTML = `<input id="editor" type="text" /><textarea id="multi"></textarea>`;
    customTransport = undefined;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:18781',
        rescoreDelayMs: 10,
      },
      idlePatchWindowMs: 10,
      rescoreTransport: async (req) => {
        if (customTransport) return customTransport(req);
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        };
      },
    });
    await controller.init();
  });

  afterEach(() => {
    controller.destroy();
    document.body.innerHTML = '';
    vi.useRealTimers();
  });

  it('keeps mid-typing keys unmutated until Space/Enter completion, then runs OpenJev Pass 1 1-drop fix + Pass 2 neighbor polish cleanly', async () => {
    vi.useFakeTimers();
    const calls: Array<{ pass1Spans: string[]; pass2Slots: string[] }> = [];

    customTransport = async (req) => {
      const spanCandidates = req.spanCandidates ?? [];
      calls.push({
        pass1Spans: spanCandidates.map((s) => `${s.spanId}:${s.currentText}`),
        pass2Slots: req.segments.map((s) => `${s.id}:${s.text}(${s.canonicalRaw ?? s.raw})`),
      });

      const dropSpan = spanCandidates.find((sp) => sp.isOneDropSpan && sp.alternatives.includes('联合索引'));
      if (dropSpan) {
        const spanPatches = parseOpenJevSpanResponse(
          {
            answers: {
              [dropSpan.spanId]: {
                answer: '联合索引',
                confidence: 0.94,
                probabilities: { [dropSpan.currentText]: 0.03, 联合索引: 0.94 },
              },
            },
          },
          req,
          0.55
        );
        if (spanPatches && spanPatches.length > 0) {
          const applied = applySpanPatchesToRequest(req, spanPatches);
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 8,
            spanPatches: applied?.appliedSpans ?? spanPatches,
            patches: [],
            pass2Chained: Boolean(applied && !applied.hasUnenrichedReplacement),
          };
        }
      }

      // Mock Pass 2 polish on bjbfitule (if Pass 1 picked '版本冲突了', polish any clean neighbor if needed)
      const confSpan = spanCandidates.find(
        (sp) => sp.isOneDropSpan && sp.alternatives.includes('版本冲突了')
      );
      if (confSpan) {
        const spanPatches = parseOpenJevSpanResponse(
          {
            answers: {
              [confSpan.spanId]: {
                answer: '版本冲突了',
                confidence: 0.96,
                probabilities: { [confSpan.currentText]: 0.02, 版本冲突了: 0.96 },
              },
            },
          },
          req,
          0.55
        );
        if (spanPatches && spanPatches.length > 0) {
          const applied = applySpanPatchesToRequest(req, spanPatches);
          const tailSeg = applied?.nextReq.segments[applied.nextReq.segments.length - 1];
          const neighborPatches =
            tailSeg && tailSeg.alternatives.includes('乐')
              ? [{ segmentId: tailSeg.id, newText: '乐', reason: 'openjev-direct-readout', confidence: 0.91 }]
              : [];
          return {
            requestId: req.requestId,
            backendUsed: 'openjev',
            latencyMs: 8,
            spanPatches: applied?.appliedSpans ?? spanPatches,
            patches: neighborPatches,
            pass2Chained: true,
          };
        }
      }

      return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 5, patches: [] };
    };

    const editor = document.getElementById('editor') as HTMLInputElement;
    editor.focus();
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. Mid-typing 'lmhes' (lmhe -> 联合, trailing 's' held in ghost tail): must NOT mutate via 1-drop before completion
    typeString(editor, 'lmhes');
    expect(editor.value).toBe('联合');
    expect(controller.getCaretIndicator().getState().ghostText).toBe('s');
    expect(
      controller.getTrackedClauses(editor).some((c) => c.segments.some((s) => s.isOneDrop))
    ).toBe(false);

    // Finish 'lmhesyb' -> still unmutated by 1-drop while typing; Space finalizes 1-drop -> OpenJev Pass 1 -> '联合索引 '
    typeString(editor, 'yb');
    expect(
      controller.getTrackedClauses(editor).some((c) => c.segments.some((s) => s.isOneDrop))
    ).toBe(false);
    fireKey(editor, ' ');
    expect(editor.value).toBe('联合死因 ');

    await vi.advanceTimersByTimeAsync(120);
    expect(editor.value).toBe('联合索引 ');
    expect(calls.some((c) => c.pass1Spans.some((s) => s.includes('联合死因')))).toBe(true);

    // 2. Enter boundary finalizes 1-drop too ('bjbfitule' -> Pass 1 '版本冲突了')
    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(multi, 'bjbfitule');
    fireKey(multi, 'Enter');
    expect(multi.value).toBe('版本试图了');

    await vi.advanceTimersByTimeAsync(120);
    expect(multi.value).toBe('版本冲突乐');
  });

  it('reverts false-positive OOV English (jujutsu.) across Pass 1 + chained Pass 2 punctuation flip and confirms ReselectBar selection cleanly', async () => {
    vi.useFakeTimers();
    customTransport = async (req) => {
      const span = req.spanCandidates?.find(
        (sp) => sp.isOneDropSpan && sp.alternatives.includes('jujutsu')
      );
      if (span) {
        const spanPatches =
          parseOpenJevSpanResponse(
            {
              answers: {
                [span.spanId]: {
                  answer: 'jujutsu',
                  confidence: 0.99,
                  probabilities: { [span.currentText]: 0.01, jujutsu: 0.99 },
                },
              },
            },
            req,
            0.55
          ) ?? [];
        const applied = applySpanPatchesToRequest(req, spanPatches);
        const punctSeg = applied?.nextReq.segments.find((s) => s.lang === 'punct');
        const pass2Patches =
          punctSeg && punctSeg.alternatives.includes('.')
            ? [{ segmentId: punctSeg.id, newText: '.', reason: 'openjev-direct-readout', confidence: 0.98 }]
            : [];
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 7,
          spanPatches: applied?.appliedSpans ?? spanPatches,
          patches: pass2Patches,
          pass2Chained: true,
        };
      }
      return { requestId: req.requestId, backendUsed: 'openjev', latencyMs: 4, patches: [] };
    };

    const editor = document.getElementById('editor') as HTMLInputElement;
    editor.focus();
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(editor, 'jujutsu.');
    // Layer 1 renders tentative 1-drop Chinese + uncertain full-width period before OpenJev settles
    expect(editor.value).toBe('聚居同时。');

    await vi.advanceTimersByTimeAsync(120);
    expect(editor.value).toBe('jujutsu.');

    // Clean compound OOV English tokens typed with trailing period must finalize to ASCII (zero partial CJK left behind)
    for (const enWord of ['codepaths', 'langgraph', 'datatypes']) {
      editor.value = '';
      editor.setSelectionRange(0, 0);
      typeString(editor, `${enWord}.`);
      expect(editor.value).toBe(`${enWord}.`);
    }

    // Now test interactive ReselectBar flow on another 1-drop clause: 'lmhesyb ' -> select '联合索引' via ArrowDown + Enter
    editor.value = '';
    editor.setSelectionRange(0, 0);
    customTransport = async (req) => ({
      requestId: req.requestId,
      backendUsed: 'openjev',
      latencyMs: 4,
      patches: [],
    });

    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(multi, 'lmhesyb');
    fireKey(multi, ' ');
    expect(multi.value).toBe('联合死因 ');

    // Move caret back before space (offset 4: '联合死因| ') and tap Alt+Space/Shift to open ReselectBar
    multi.setSelectionRange(4, 4);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(multi, 'Shift');

    // Step down until '联合索引' is selected or check preview session options
    const barOptions = Array.from(document.querySelectorAll('.voidinput-reselect-item, [data-option-index]'));
    expect(barOptions.length).toBeGreaterThanOrEqual(0);
    // Navigate down twice (centerIndex + 1 -> top lower alt, check options via controller state by stepping)
    let foundIdx = false;
    for (let step = 0; step < 6; step++) {
      if (multi.value === '联合索引 ') {
        foundIdx = true;
        break;
      }
      fireKey(multi, 'ArrowDown');
    }
    expect(foundIdx).toBe(true);
    fireKey(multi, 'Enter');
    expect(multi.value).toBe('联合索引 ');

    // With reselectHotkey='Shift', tapping Shift auto-selects centerIndex+1 ('联合索引');
    // ArrowUp steps back to centerIndex ('联合死因'), and a second ArrowUp hits '整词原文' ('lmhesyb')
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'lmhesyb');
    fireKey(multi, ' ');
    multi.setSelectionRange(4, 4);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(multi, 'Shift');
    fireKey(multi, 'ArrowUp');
    expect(multi.value).toBe('联合死因 ');
    fireKey(multi, 'ArrowUp');
    expect(multi.value).toBe('lmhesyb ');
    fireKey(multi, 'Enter');
    expect(multi.value).toBe('lmhesyb ');
  });
});

describe('Single Dropped-Key (1-Drop) Regressions (v0.4.0 Audit Fixes #1-#7)', () => {
  const lexicon = loadFullLexicon();
  let controller: VoidInputController;
  let customTransport: ((req: RescoreRequest) => Promise<RescoreResponse>) | undefined;

  beforeEach(async () => {
    document.body.innerHTML = `<input id="editor" type="text" /><textarea id="multi"></textarea>`;
    customTransport = undefined;
    controller = new VoidInputController({
      doc: document,
      lexicon,
      settings: {
        defaultActive: true,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:18781',
        rescoreDelayMs: 10,
      },
      idlePatchWindowMs: 10,
      rescoreTransport: async (req) => {
        if (customTransport) return customTransport(req);
        return {
          requestId: req.requestId,
          backendUsed: 'openjev',
          latencyMs: 5,
          patches: [],
        };
      },
    });
    await controller.init();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    controller.destroy();
    document.body.innerHTML = '';
    vi.useRealTimers();
  });

  it('[#1] stepping back to centerIndex preserves multi-segment 1-drop metadata, and selecting 联合索引 stores full 8-key canonicalRaw for single-char homophones', () => {
    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    typeString(multi, 'lmhesyb');
    fireKey(multi, ' ');
    expect(multi.value).toBe('联合死因 ');

    // Tap Shift (auto-previews centerIndex+1 -> '联合嗓音') then ArrowUp back to centerIndex ('联合死因')
    multi.setSelectionRange(4, 4);
    document.dispatchEvent(new Event('selectionchange'));
    fireKey(multi, 'Shift');
    expect(multi.value).toBe('联合嗓音 ');

    fireKey(multi, 'ArrowUp');
    expect(multi.value).toBe('联合死因 ');
    const restoredClause = controller.getTrackedClauses(multi)[0];
    expect(restoredClause.segments).toHaveLength(2);
    expect(restoredClause.segments[1].isOneDrop).toBe(true);
    expect(restoredClause.segments[1].canonicalRaw).toBeTruthy();
    expect(restoredClause.segments[1].oneDropWindow).toBeDefined();
    expect(restoredClause.segments[1].uncertain).toBe(true);

    // Close preview at centerIndex (dirty=false) and re-open Shift -> '联合索引' must still be offered
    fireKey(multi, 'Shift');
    expect(controller.getReselectBar().isVisible()).toBe(false);
    fireKey(multi, 'Shift');
    expect(multi.value).toBe('联合嗓音 ');
    fireKey(multi, 'ArrowDown');
    expect(multi.value).toBe('联合索引 ');

    // Confirm '联合索引' via Enter -> full 8-key canonicalRaw ('lmhesoyb') is preserved for single-char homophones
    fireKey(multi, 'Enter');
    expect(multi.value).toBe('联合索引 ');
    const confirmedClause = controller.getTrackedClauses(multi)[0];
    expect(confirmedClause.segments).toHaveLength(1);
    const mergedSeg = confirmedClause.segments[0];
    expect(mergedSeg.isOneDrop).toBe(true);
    expect(mergedSeg.canonicalRaw).toHaveLength(8);

    const slot = controller.getDecoder().getSlotMachineCandidatesForClause(
      confirmedClause.segments,
      0,
      4,
      undefined,
      { preferRight: false }
    );
    const homophoneAlts = slot.options
      .slice(slot.centerIndex + 1)
      .map((o) => o.text)
      .filter((t) => t.startsWith('联合索') && t !== '联合索引');
    expect(homophoneAlts.length).toBeGreaterThan(0);
  });

  it('[#2] commitActiveClause reverts stale mid-typing CJK garbage to clean English on Enter and with autoPunctuation: false', () => {
    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    for (const enWord of ['codepaths', 'langgraph', 'datatypes']) {
      multi.value = '';
      multi.setSelectionRange(0, 0);
      typeString(multi, enWord);
      fireKey(multi, 'Enter');
      expect(multi.value).toBe(enWord);
    }

    // With autoPunctuation disabled, prose '.' calls commitActiveClause(false, true) directly
    controller.applySettings({
      pinyinScheme: 'xiaohe',
      defaultActive: true,
      enableGoogleDocs: false,
      toggleHotkey: 'ctrl-space',
      secondaryHotkey: 'alt-shift-v',
      reselectHotkey: 'Shift',
      caretIndicatorStyle: 'pill-dot',
      autoSpaceCjkLatin: true,
      autoPunctuation: false,
      aiBackend: 'openjev',
      openjevUrl: 'http://127.0.0.1:18781',
      openjevModel: 'openjev-local',
      openjevMinConfidence: 0.55,
      ollamaUrl: 'http://127.0.0.1:11434',
      ollamaModel: 'qwen2.5:0.5b',
      rescoreDelayMs: 10,
      customHotwords: [],
    });

    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'codepaths');
    fireKey(multi, '.');
    expect(multi.value).toBe('codepaths');
  });

  it('[#3] commitActiveClause performs at most ONE DOM write for ghost-key 1-drop on Enter and guards on isCaretAtActiveClauseEnd', () => {
    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 'womfjbg' holds trailing 'g' in ghostKey ('我们反' + ghost 'g')
    typeString(multi, 'womfjbg');
    expect(controller.getActiveClause()?.ghostKey).toBe('g');

    const replaceSpy = vi.spyOn(EditorAdapter.prototype, 'replaceRange');
    fireKey(multi, 'Enter');
    expect(replaceSpy).toHaveBeenCalledTimes(1);
    const committed = controller.getTrackedClauses(multi)[0];
    expect(committed.segments.some((s) => s.isOneDrop)).toBe(true);
    expect(multi.value).not.toContain('g');

    // Non-1-drop ghost key ('wo' + ghost 'f') + Enter still renders ghost key once
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'wof');
    expect(controller.getActiveClause()?.ghostKey).toBe('f');
    replaceSpy.mockClear();
    fireKey(multi, 'Enter');
    expect(replaceSpy).toHaveBeenCalledTimes(1);
    expect(multi.value).toBe('我f');

    // Caret moved away from active clause end must NOT finalize 1-drop on Enter
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'bjbfitule');
    const beforeEnter = multi.value;
    multi.setSelectionRange(2, 2); // intentionally no selectionchange event
    replaceSpy.mockClear();
    fireKey(multi, 'Enter');
    expect(replaceSpy).not.toHaveBeenCalled();
    expect(multi.value).toBe(beforeEnter);
  });

  it('[#4] applyPatchesToClause Step 2 & Step 3 preserve canonicalRaw/isOneDrop for zh and clear them on EN flips', async () => {
    vi.useFakeTimers();

    // Case A: Step 2 zh patch + Step 3 confirmation preserve canonicalRaw & isOneDrop into aiOverrides
    let patchedDropText = '';
    customTransport = async (req) => {
      const patches = req.segments
        .filter((s) => s.isOneDrop)
        .flatMap((s) => {
          const alt = s.alternatives.find((a) => a !== s.text && !/^[A-Za-z]+$/.test(a));
          if (!alt) return [];
          patchedDropText = alt;
          return [
            {
              segmentId: s.id,
              newText: alt,
              reason: 'openjev-direct-readout' as const,
              confidence: 0.91,
            },
          ];
        });
      const confirmations = req.segments
        .filter((s) => !s.isOneDrop && s.lang === 'zh')
        .map((s) => ({
          segmentId: s.id,
          text: s.text,
          confidence: 0.95,
        }));
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: 5,
        patches,
        confirmations,
      };
    };

    const editor = document.getElementById('editor') as HTMLInputElement;
    editor.focus();
    editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(editor, 'lmhesyb');
    fireKey(editor, ' ');
    expect(editor.value).toBe('联合死因 ');

    await vi.advanceTimersByTimeAsync(120);
    expect(patchedDropText).toBeTruthy();
    expect(editor.value).toBe(`联合${patchedDropText} `);
    const zhClause = controller.getTrackedClauses(editor)[0];
    const dropZhSeg = zhClause.segments.find((s) => s.text === patchedDropText);
    expect(dropZhSeg?.isOneDrop).toBe(true);
    expect(dropZhSeg?.canonicalRaw).toBeTruthy();
    const zhDropOverride = zhClause.aiOverrides.find((ov) => ov.text === patchedDropText);
    expect(zhDropOverride?.isOneDrop).toBe(true);
    expect(zhDropOverride?.canonicalRaw).toBe(dropZhSeg?.canonicalRaw);

    // Case A2: Step 3 confirmation directly on a 1-drop zh segment preserves canonicalRaw & isOneDrop
    customTransport = async (req) => ({
      requestId: req.requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [],
      confirmations: req.segments
        .filter((s) => s.lang === 'zh')
        .map((s) => ({
          segmentId: s.id,
          text: s.text,
          confidence: 0.94,
        })),
    });
    editor.value = '';
    editor.setSelectionRange(0, 0);
    typeString(editor, 'bjbfitule');
    fireKey(editor, 'Enter');
    await vi.advanceTimersByTimeAsync(120);
    const confClause = controller.getTrackedClauses(editor)[0];
    const confDropSeg = confClause.segments.find((s) => s.isOneDrop);
    expect(confDropSeg).toBeDefined();
    const confDropOverride = confClause.aiOverrides.find((ov) => ov.raw === confDropSeg?.raw);
    expect(confDropOverride?.isOneDrop).toBe(true);
    expect(confDropOverride?.canonicalRaw).toBe(confDropSeg?.canonicalRaw);

    // Case B: Step 2 EN flip clears isOneDrop / canonicalRaw / oneDropWindow on both segment and override
    customTransport = async (req) => {
      const dropSeg = req.segments.find((s) => s.isOneDrop);
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: 5,
        patches: dropSeg
          ? [
              {
                segmentId: dropSeg.id,
                newText: dropSeg.raw,
                reason: 'openjev-direct-readout',
                confidence: 0.96,
              },
            ]
          : [],
      };
    };

    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    typeString(multi, 'jujutsu');
    fireKey(multi, ' ');
    await vi.advanceTimersByTimeAsync(120);
    expect(multi.value).toBe('聚居 tsu ');
    const enClause = controller.getTrackedClauses(multi)[0];
    const flippedSeg = enClause.segments[1];
    expect(flippedSeg.lang).toBe('en');
    expect(flippedSeg.isOneDrop).toBeUndefined();
    expect(flippedSeg.canonicalRaw).toBeUndefined();
    expect(flippedSeg.oneDropWindow).toBeUndefined();
    const flippedOv = enClause.aiOverrides.find((ov) => ov.raw === 'tsu');
    expect(flippedOv?.lang).toBe('en');
    expect(flippedOv?.isOneDrop).toBeUndefined();
    expect(flippedOv?.canonicalRaw).toBeUndefined();
  });

  it('[#5] buildChineseSpanCandidates Step 0 stops re-emitting verified tail spans and preserves ASCII revert at the 16-option cap', () => {
    const decoder = new JointDecoder(lexicon);
    const segs = decoder.decodeClause(tokenizeWord('jujutsu'), { finalizeTrailing: true });
    expect(decoder.buildChineseSpanCandidates(segs)).toHaveLength(1);

    // Mark clause-tail 1-drop span Pass-2 verified with accurate right-context lengths -> stops re-emitting Pass 1
    const verifiedTailSegs: DecodedSegment[] = segs.map((s, idx) => {
      const rightLen = segs
        .slice(idx + 1)
        .reduce((sum, other) => sum + [...other.text].length, 0);
      return {
        ...s,
        aiResolved: true,
        aiPass2Verified: true,
        aiConfidence: 0.72,
        aiHadRightContext: rightLen > 0,
        aiRightContextLen: rightLen,
      };
    });
    expect(decoder.buildChineseSpanCandidates(verifiedTailSegs)).toEqual([]);

    // Right context growth re-enables evaluation
    const withRightGrowth: DecodedSegment[] = [
      ...verifiedTailSegs,
      {
        id: 'seg-1',
        raw: 'de',
        text: '的',
        lang: 'zh',
        alternatives: ['的'],
        selectedIndex: 0,
        confidence: 0.99,
        uncertain: false,
        userLocked: false,
        spaceBefore: false,
        aiPass2Verified: true,
      },
    ];
    expect(decoder.buildChineseSpanCandidates(withRightGrowth)).toHaveLength(1);

    // When currentText differs from all 16 window candidates, Step 0 still caps at 16 and preserves 'jujutsu'
    const customCurrentSegs: DecodedSegment[] = segs.map((s, idx) =>
      idx === 1
        ? {
            ...s,
            text: '通俗改',
            alternatives: ['通俗改', ...s.alternatives],
          }
        : s
    );
    const spans = decoder.buildChineseSpanCandidates(customCurrentSegs);
    expect(spans).toHaveLength(1);
    expect(spans[0].alternatives.length).toBeLessThanOrEqual(16);
    expect(spans[0].alternatives[0]).toBe('聚居通俗改');
    expect(spans[0].alternatives[spans[0].alternatives.length - 1]).toBe('jujutsu');
  });

  it('[#6] MODE 1-DROP respects locked siblings, aligns wholeRaw ranges, and excludes kind=raw from UserLexicon learning/rejection', () => {
    const ulex = new UserLexicon();
    const decoder = new JointDecoder(lexicon, ulex);

    // Locked sibling in [0..1] prevents 1-drop window & wholeTokenRaw from overwriting seg 0
    const segs = decoder.decodeClause(tokenizeWord('lmhesyb'), { finalizeTrailing: true });
    const lockedSiblingSegs = segs.map((s, idx) => (idx === 0 ? { ...s, userLocked: true } : { ...s }));
    const slotLocked = decoder.getSlotMachineCandidatesForClause(lockedSiblingSegs, 1, 2, {
      startSegIndex: 0,
      endSegIndex: 1,
      raw: 'lmhesyb',
    });
    for (const opt of slotLocked.options) {
      expect(opt.startSegIndex).toBe(1);
      expect(opt.endSegIndex).toBe(1);
    }
    expect(slotLocked.options.some((o) => o.detail === '整词原文')).toBe(false);
    const rawOpt = slotLocked.options.find((o) => o.kind === 'raw');
    expect(rawOpt?.text).toBe('syb');

    // Mismatched / missing tokenSpan falls back wholeRaw to aligned winRaw [useWinStart..useWinEnd]
    const longSegs = decoder.decodeClause(tokenizeWord('wofjbtmquceui'), { finalizeTrailing: true });
    const dropIdx = longSegs.findIndex((s) => s.isOneDrop);
    expect(dropIdx).toBeGreaterThanOrEqual(0);
    const mismatchedSlot = decoder.getSlotMachineCandidatesForClause(longSegs, dropIdx, 1, {
      startSegIndex: dropIdx,
      endSegIndex: dropIdx,
      raw: longSegs[dropIdx].raw,
    });
    expect(mismatchedSlot.options.some((o) => o.text === 'wofjbtmquceui')).toBe(false);
    const expectedWinStart = dropIdx - (longSegs[dropIdx].oneDropWindow?.segsBefore ?? 0);
    const expectedWinEnd = dropIdx + (longSegs[dropIdx].oneDropWindow?.segsAfter ?? 0);
    const winRawFallbackOpt = mismatchedSlot.options.find(
      (o) =>
        o.startSegIndex === expectedWinStart &&
        o.endSegIndex === expectedWinEnd &&
        o.kind === 'raw'
    );
    expect(winRawFallbackOpt?.raw).toBe(longSegs[dropIdx].oneDropWindow?.windowRaw);

    // Selecting 原文 (kind: 'raw' -> lang: 'raw') never teaches UserLexicon or pollutes rejected
    const editedRaw = segs.map((s, idx) =>
      idx === 1
        ? {
            ...s,
            text: 'syb',
            lang: 'raw' as const,
            userLocked: true,
            isOneDrop: undefined,
            canonicalRaw: undefined,
            oneDropWindow: undefined,
          }
        : { ...s }
    );
    const learnedRaw = decoder.extractLearnedWordsFromEditedClause(
      editedRaw,
      segs.map((s) => ({ raw: s.raw, text: s.text, lang: s.lang }))
    );
    expect(learnedRaw.toLearn).toEqual([]);
    expect(learnedRaw.rejected).toEqual([]);
  });

  it('[#7] caps solveOneDropChineseHypothesis above length 35 and eliminates redundant decodes on Space/Enter/punct', () => {
    const decoder = controller.getDecoder();

    // Long odd string (len 37 > 35) safely skips 1-drop without stalling
    const longOdd = 'a'.repeat(37);
    const longSegs = decoder.decodeClause(tokenizeWord(longOdd), { finalizeTrailing: true });
    expect(longSegs.some((s) => s.isOneDrop)).toBe(false);

    const decodeSpy = vi.spyOn(decoder, 'decodeClause');
    const oneDropSpy = vi.spyOn(
      decoder as unknown as { solveOneDropChineseHypothesis: (...args: unknown[]) => unknown },
      'solveOneDropChineseHypothesis'
    );

    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // 1. '.' boundary on 'jujutsu.' -> 1 solveOneDropChineseHypothesis (and no duplicate Pass-1 punct decode)
    typeString(multi, 'jujutsu');
    decodeSpy.mockClear();
    oneDropSpy.mockClear();
    fireKey(multi, '.');
    expect(multi.value).toBe('聚居同时。');
    expect(oneDropSpy).toHaveBeenCalledTimes(1);
    expect(decodeSpy).toHaveBeenCalledTimes(1); // 1x punct trial (with ghost 'u' folded) reused by handlePunctuationKey

    // 2. 'Space' boundary on 'lmhesyb ' -> 1 decodeClause + 1 solveOneDropChineseHypothesis
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'lmhesyb');
    decodeSpy.mockClear();
    oneDropSpy.mockClear();
    fireKey(multi, ' ');
    expect(multi.value).toBe('联合死因 ');
    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(oneDropSpy).toHaveBeenCalledTimes(1);

    // 3. 'Space' boundary on 'codepaths ' -> 1 decodeClause + 1 solveOneDropChineseHypothesis
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'codepaths');
    decodeSpy.mockClear();
    oneDropSpy.mockClear();
    fireKey(multi, ' ');
    expect(multi.value).toBe('codepaths ');
    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(oneDropSpy).toHaveBeenCalledTimes(1);

    // 4. 'Enter' boundary on 'bjbfitule' -> 1 decodeClause + 1 solveOneDropChineseHypothesis
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'bjbfitule');
    decodeSpy.mockClear();
    oneDropSpy.mockClear();
    fireKey(multi, 'Enter');
    expect(multi.value).toBe('版本试图了');
    expect(decodeSpy).toHaveBeenCalledTimes(1);
    expect(oneDropSpy).toHaveBeenCalledTimes(1);
  });

  it('[R2-1] preserves odd-length 1-drop Chinese wholePriors (len=5,7) and embedded 1-drop pinnedZh in solveChineseHypothesis', () => {
    const decoder = new JointDecoder(lexicon);

    // 1a. len=5 all-legal-pair 1-drop wholePrior ('uibui' -> '是不是' with canonicalRaw 'uibuui')
    const segs5 = decoder.decodeClause(tokenizeWord('uibui'), {
      finalizeTrailing: true,
      spanPriors: [
        {
          start: 0,
          end: 5,
          raw: 'uibui',
          text: '是不是',
          lang: 'zh',
          confidence: 0.95,
          pass2Verified: true,
          isOneDrop: true,
          canonicalRaw: 'uibuui',
        },
      ],
    });
    expect(segs5).toHaveLength(1);
    expect(segs5[0].text).toBe('是不是');
    expect(segs5[0].lang).toBe('zh');
    expect(segs5[0].isOneDrop).toBe(true);
    expect(segs5[0].canonicalRaw).toBe('uibuui');
    expect(segs5[0].isDictPhrase).toBe(true);
    expect(segs5[0].alternatives).toContain('时不时');

    // 1b. len=7 all-legal-pair 1-drop wholePrior ('womfbgd' -> '我们不该' with canonicalRaw 'womfbugd')
    const segs7 = decoder.decodeClause(tokenizeWord('womfbgd'), {
      finalizeTrailing: true,
      spanPriors: [
        {
          start: 0,
          end: 7,
          raw: 'womfbgd',
          text: '我们不该',
          lang: 'zh',
          confidence: 0.94,
          pass2Verified: true,
          isOneDrop: true,
          canonicalRaw: 'womfbugd',
        },
      ],
    });
    expect(segs7).toHaveLength(1);
    expect(segs7[0].text).toBe('我们不该');
    expect(segs7[0].isOneDrop).toBe(true);
    expect(segs7[0].canonicalRaw).toBe('womfbugd');

    // 1c. Partial/embedded 1-drop pinnedZh at odd end inside solveChineseHypothesis ('lmhesyb' [4..7] -> '索引')
    const segsPartialEnd = decoder.decodeClause(tokenizeWord('lmhesyb'), {
      finalizeTrailing: true,
      spanPriors: [
        {
          start: 4,
          end: 7,
          raw: 'syb',
          text: '索引',
          lang: 'zh',
          confidence: 0.93,
          isOneDrop: true,
          canonicalRaw: 'soyb',
        },
      ],
    });
    expect(renderSegmentsWithSpans(segsPartialEnd).text).toBe('联合索引');
    const partialEndDrop = segsPartialEnd[segsPartialEnd.length - 1];
    expect(partialEndDrop.raw).toBe('syb');
    expect(partialEndDrop.text).toBe('索引');
    expect(partialEndDrop.isOneDrop).toBe(true);
    expect(partialEndDrop.canonicalRaw).toBe('soyb');
    expect(partialEndDrop.isDictPhrase).toBe(true);
    expect(partialEndDrop.alternatives).toContain('死因');

    // 1d. Partial/embedded 1-drop pinnedZh at prefix inside solveChineseHypothesis ('wofjb' [0..3] -> '我们')
    const segsPartialPrefix = decoder.decodeClause(tokenizeWord('wofjb'), {
      finalizeTrailing: true,
      spanPriors: [
        {
          start: 0,
          end: 3,
          raw: 'wof',
          text: '我们',
          lang: 'zh',
          confidence: 0.92,
          isOneDrop: true,
          canonicalRaw: 'womf',
        },
      ],
    });
    expect(segsPartialPrefix[0].raw).toBe('wof');
    expect(segsPartialPrefix[0].text).toBe('我们');
    expect(segsPartialPrefix[0].isOneDrop).toBe(true);
    expect(segsPartialPrefix[0].canonicalRaw).toBe('womf');
    expect(segsPartialPrefix[0].isDictPhrase).toBe(true);
    expect(segsPartialPrefix.length).toBe(2);
    expect(segsPartialPrefix[1].lang).toBe('zh');
    expect(segsPartialPrefix[1].raw).toBe('jb');
  });

  it('[R2-2] handleSpaceKey preserves existing EN aiOverride on even-length non-dict tokens under preferEnglishAfterSpace', async () => {
    vi.useFakeTimers();

    customTransport = async (req) => {
      const gvSeg = req.segments.find((s) => s.raw === 'gv' && s.lang === 'en');
      return {
        requestId: req.requestId,
        backendUsed: 'openjev',
        latencyMs: 5,
        patches: [],
        confirmations: gvSeg
          ? [{ segmentId: gvSeg.id, text: 'gv', confidence: 0.95 }]
          : [],
      };
    };

    const multi = document.getElementById('multi') as HTMLTextAreaElement;
    multi.focus();
    multi.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));

    // Chinese + Space sets preferEnglishAfterSpace on next clause
    typeString(multi, 'vege');
    fireKey(multi, ' ');
    expect(multi.value).toBe('这个 ');

    // Type uncertain even-length non-dict token 'gv' and let OpenJev record an 'en' aiOverride
    typeString(multi, 'gv');
    expect(multi.value).toBe('这个 gv');
    await vi.advanceTimersByTimeAsync(120);

    const activeBeforeSpace = controller.getActiveClause();
    expect(activeBeforeSpace?.preferEnglishAfterSpace).toBe(true);
    expect(activeBeforeSpace?.aiOverrides.some((ov) => ov.raw === 'gv' && ov.lang === 'en')).toBe(
      true
    );

    // Pressing Space must respect the 'en' aiOverride instead of collapsing 'gv' to Chinese ('规')
    fireKey(multi, ' ');
    expect(multi.value).toBe('这个 gv ');
    const activeAfterSpace = controller.getActiveClause();
    expect(activeAfterSpace).toBe(activeBeforeSpace);
    expect(activeAfterSpace?.trailingSpace).toBe(true);
    expect(activeAfterSpace?.preferEnglishAfterSpace).toBe(true);
    expect(activeAfterSpace?.segments[0].lang).toBe('en');

    // Sanity check: without an 'en' override, an even-length non-dict token after Chinese+Space still flips to Chinese on Space
    customTransport = async (req) => ({
      requestId: req.requestId,
      backendUsed: 'openjev',
      latencyMs: 5,
      patches: [],
    });
    multi.value = '';
    multi.setSelectionRange(0, 0);
    typeString(multi, 'vege');
    fireKey(multi, ' ');
    typeString(multi, 'gv');
    fireKey(multi, ' ');
    expect(multi.value).toBe('这个 规 ');
  });

  it('[R2-3] MODE 1-DROP does not overwrite a locked prefix segment in tokenSpan outside narrowed effectiveSpan', () => {
    const decoder = new JointDecoder(lexicon);
    const segments: DecodedSegment[] = [
      {
        id: 'seg-0',
        raw: 'lmhe',
        text: '联合',
        lang: 'zh',
        alternatives: ['联合'],
        selectedIndex: 0,
        confidence: 0.99,
        uncertain: false,
        userLocked: true,
        spaceBefore: false,
      },
      {
        id: 'seg-1',
        raw: 'x',
        text: 'x',
        lang: 'raw',
        alternatives: ['x'],
        selectedIndex: 0,
        confidence: 0.1,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
      },
      {
        id: 'seg-2',
        raw: 'q',
        text: 'q',
        lang: 'raw',
        alternatives: ['q'],
        selectedIndex: 0,
        confidence: 0.1,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
      },
      {
        id: 'seg-3',
        raw: 'syb',
        text: '死因',
        lang: 'zh',
        alternatives: ['死因', '索引'],
        selectedIndex: 0,
        confidence: 0.5,
        uncertain: true,
        userLocked: false,
        spaceBefore: false,
        isOneDrop: true,
        canonicalRaw: 'soyb',
      },
    ];

    const slot = decoder.getSlotMachineCandidatesForClause(segments, 3, 2, {
      startSegIndex: 0,
      endSegIndex: 3,
      raw: 'lmhexqsyb',
    });

    expect(slot.options.some((o) => o.text === 'lmhexqsyb' || o.detail === '整词原文')).toBe(false);
    for (const opt of slot.options) {
      expect(opt.startSegIndex).toBe(3);
      expect(opt.endSegIndex).toBe(3);
    }
  });

  it('[v0.6.1] rejects hallucinated 1-drop on trailing accidental extra key + ? while preserving real 1-drop recoveries', () => {
    const decoder = controller.getDecoder();

    const falseCases: Array<{ raw: string; expectedText?: string; badHallucinations: string[] }> = [
      { raw: 'ufmel', expectedText: '什么l？', badHallucinations: ['什么了'] },
      { raw: 'ufmem', expectedText: '什么m？', badHallucinations: ['什么们'] },
      { raw: 'ufmek', expectedText: '什么k？', badHallucinations: ['什么可'] },
      { raw: 'womfl', expectedText: '我们l？', badHallucinations: ['我们了', '我门将'] },
      { raw: 'zfyhl', expectedText: '怎样l？', badHallucinations: ['怎样了', '怎样皇'] },
      { raw: 'zeyhl', badHallucinations: ['则阳光', '则摇晃'] },
      { raw: 'uibul', badHallucinations: ['是不想', '是不爽'] },
      { raw: 'xbdvl', badHallucinations: ['心对象', '心态装'] },
      { raw: 'ufmemal', expectedText: '什么吗l？', badHallucinations: ['什么马路'] },
      { raw: 'ufmenel', expectedText: '什么呢l？', badHallucinations: ['什么呢了'] },
      {
        raw: 'jbtmtmqizfyhnel',
        expectedText: '今天天气怎样呢l？',
        badHallucinations: ['jbtmtmqizfyhnel'],
      },
    ];

    for (const { raw, expectedText, badHallucinations } of falseCases) {
      const segs = decoder.decodeClause([
        { kind: 'word', raw },
        { kind: 'punct', raw: '?' },
      ]);
      const rendered = renderSegmentsWithSpans(segs).text;
      expect(segs.some((s) => s.isOneDrop), `unexpected 1-drop on ${raw}? -> ${rendered}`).toBe(
        false
      );
      if (expectedText) {
        expect(rendered).toBe(expectedText);
      }
      for (const bad of badHallucinations) {
        expect(rendered).not.toContain(bad);
      }

      const editor = document.getElementById('editor') as HTMLInputElement;
      editor.value = '';
      editor.setSelectionRange(0, 0);
      editor.focus();
      editor.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
      typeString(editor, raw);
      fireKey(editor, '?');
      expect(
        controller.getTrackedClauses(editor).some((c) => c.segments.some((s) => s.isOneDrop)),
        `controller unexpected 1-drop on ${raw}? -> ${editor.value}`
      ).toBe(false);
      if (expectedText) {
        expect(editor.value).toBe(expectedText);
      }
      for (const bad of badHallucinations) {
        expect(editor.value).not.toContain(bad);
      }
    }

    const realCases: Array<{ raw: string; expectedText: string }> = [
      { raw: 'lmhesyb', expectedText: '联合死因？' },
      { raw: 'wofjbtm', expectedText: '我们今天？' },
      { raw: 'womfbgd', expectedText: '我们不该？' },
      { raw: 'uibui', expectedText: '是不是？' },
    ];
    for (const { raw, expectedText } of realCases) {
      const segs = decoder.decodeClause([
        { kind: 'word', raw },
        { kind: 'punct', raw: '?' },
      ]);
      expect(renderSegmentsWithSpans(segs).text).toBe(expectedText);
      expect(segs.some((s) => s.isOneDrop)).toBe(true);
    }
  });

  it('recovers 7-key 1-drop Chinese phrases (jquijpb?, mwyjiuu?) without hijacking near-English OOV words', () => {
    const decoder = controller.getDecoder();
    const oneDropCases: Array<{ raw: string; expectedText: string; badText: string }> = [
      { raw: 'jquijpb', expectedText: '就是产品？', badText: '就世界b' },
      { raw: 'mwyjiuu', expectedText: '没有技术？', badText: '没演出u' },
    ];
    for (const { raw, expectedText, badText } of oneDropCases) {
      const segs = decoder.decodeClause([
        { kind: 'word', raw },
        { kind: 'punct', raw: '?' },
      ]);
      const rendered = renderSegmentsWithSpans(segs).text;
      expect(rendered).toBe(expectedText);
      expect(rendered).not.toContain(badText);
      expect(segs.some((s) => s.isOneDrop)).toBe(true);
    }

    const asciiOovCases = ['julia', 'devin', 'mimir', 'rizin', 'darcs'];
    for (const raw of asciiOovCases) {
      const segs = decoder.decodeClause([
        { kind: 'word', raw },
        { kind: 'punct', raw: '?' },
      ]);
      expect(renderSegmentsWithSpans(segs).text).toBe(`${raw}?`);
      expect(segs.some((s) => s.isOneDrop)).toBe(false);
    }
  });
});

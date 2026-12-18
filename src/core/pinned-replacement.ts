import type { DecodedSegment, LexiconData } from '../shared/types';
import type { JointDecoder, RenderedSpan, ReselectOption } from './decoder';
import { getQuanpinIndex } from './quanpin';

export interface SplitReplacementAroundPinsParams {
  option: ReselectOption;
  baseSegments: DecodedSegment[];
  decoder: JointDecoder | null;
  lexicon: LexiconData | null;
  isInitial: boolean;
  nextId: (baseSegId: string, charIndex: number) => string;
}

export interface SplitReplacementAroundPinsResult {
  nextSegments: DecodedSegment[];
  replacementSeg: DecodedSegment;
  chosenSegments: DecodedSegment[];
  didSplitAroundPins: boolean;
}

function collectExistingPinnedOffsetsInRange(
  segments: DecodedSegment[],
  startSegIndex: number,
  endSegIndex: number,
  expectedCharCount: number
): Set<number> {
  const pinned = new Set<number>();
  let totalBaseChars = 0;
  for (let i = startSegIndex; i <= endSegIndex && i < segments.length; i++) {
    totalBaseChars += [...segments[i].text].length;
  }
  if (totalBaseChars !== expectedCharCount) {
    return pinned;
  }

  let baseOffset = 0;
  for (let i = startSegIndex; i <= endSegIndex && i < segments.length; i++) {
    const bs = segments[i];
    const bChars = [...bs.text];
    if (bs.synthesizedFromDom && !bs.userLocked) {
      baseOffset += bChars.length;
      continue;
    }
    const bPins = bs.pinnedChars ? Object.entries(bs.pinnedChars) : [];
    if (bPins.length > 0) {
      for (const [k] of bPins) {
        const rel = Number(k);
        if (Number.isInteger(rel) && rel >= 0 && rel < bChars.length) {
          pinned.add(baseOffset + rel);
        }
      }
    } else if (bs.userLocked) {
      for (let k = 0; k < bChars.length; k++) {
        pinned.add(baseOffset + k);
      }
    }
    baseOffset += bChars.length;
  }
  return pinned;
}

/**
 * Split a Mode-A or One-Drop candidate replacement into per-character Chinese segments
 * whenever only a strict subset of characters in `[startSegIndex..endSegIndex]` was
 * explicitly pinned by the user, leaving unedited neighbors unlocked for Layer 2 OpenJev.
 */
export function splitReplacementAroundPins(
  params: SplitReplacementAroundPinsParams
): SplitReplacementAroundPinsResult | null {
  const { option: opt, baseSegments, decoder, lexicon, isInitial, nextId } = params;
  const nextSegments = baseSegments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
    ...(s.pinnedChars ? { pinnedChars: { ...s.pinnedChars } } : {}),
    ...(s.syllables ? { syllables: [...s.syllables] } : {}),
    ...(s.dictPhrases ? { dictPhrases: [...s.dictPhrases] } : {}),
    ...(s.oneDropWindow
      ? {
          oneDropWindow: {
            ...s.oneDropWindow,
            candidates: s.oneDropWindow.candidates.map((c) => ({ ...c })),
          },
        }
      : {}),
  }));

  const firstReplaced = nextSegments[opt.startSegIndex];
  if (!firstReplaced) return null;

  const chosenLang: DecodedSegment['lang'] =
    opt.kind === 'punct'
      ? 'punct'
      : opt.kind === 'en'
        ? 'en'
        : opt.kind === 'raw'
          ? 'raw'
          : 'zh';

  const repChars = [...opt.replacementText];
  const removeCount = opt.endSegIndex - opt.startSegIndex + 1;
  const pinnedIndices = new Set<number>();

  if (!isInitial && chosenLang === 'zh') {
    if (opt.pinnedCharsInReplacement) {
      for (const k of Object.keys(opt.pinnedCharsInReplacement)) {
        const ci = Number(k);
        if (Number.isInteger(ci) && ci >= 0 && ci < repChars.length) {
          pinnedIndices.add(ci);
        }
      }
    }

    for (const ci of collectExistingPinnedOffsetsInRange(
      nextSegments,
      opt.startSegIndex,
      opt.endSegIndex,
      repChars.length
    )) {
      pinnedIndices.add(ci);
    }

    if (
      pinnedIndices.size === 0 &&
      opt.pinnedCharsInReplacement === undefined &&
      opt.highlightRangeInReplacement
    ) {
      for (
        let ci = opt.highlightRangeInReplacement.start;
        ci < opt.highlightRangeInReplacement.end && ci < repChars.length;
        ci++
      ) {
        if (ci >= 0) pinnedIndices.add(ci);
      }
    }
  }

  const fullPinnedRecord: Record<number, string> | undefined =
    !isInitial && chosenLang === 'zh' && repChars.length > 0
      ? Object.fromEntries(
          (pinnedIndices.size > 0
            ? Array.from(pinnedIndices)
            : repChars.map((_, idx) => idx)
          ).map((idx) => [idx, repChars[idx]])
        )
      : undefined;

  const segOneDropWindow = nextSegments
    .slice(opt.startSegIndex, opt.endSegIndex + 1)
    .find((s) => s.oneDropWindow)?.oneDropWindow;

  const isQuanpin = decoder?.getPinyinScheme() === 'quanpin';
  const replacementSeg: DecodedSegment = {
    ...firstReplaced,
    raw: opt.raw,
    text: opt.replacementText,
    lang: chosenLang,
    alternatives: Array.from(
      new Set([opt.replacementText, ...firstReplaced.alternatives, opt.raw])
    ),
    selectedIndex: 0,
    uncertain: isInitial ? firstReplaced.uncertain : false,
    userLocked: isInitial
      ? firstReplaced.userLocked
      : !(chosenLang === 'zh' && pinnedIndices.size > 0 && pinnedIndices.size < repChars.length),
    isDictPhrase: undefined,
    dictPhrases: undefined,
    synthesizedFromDom: isInitial ? firstReplaced.synthesizedFromDom : undefined,
    isOneDrop: chosenLang === 'zh' && opt.isOneDrop ? true : undefined,
    canonicalRaw:
      chosenLang === 'zh' && opt.canonicalRaw ? opt.canonicalRaw : undefined,
    syllables:
      chosenLang === 'zh' && opt.syllables && opt.syllables.length === repChars.length
        ? [...opt.syllables]
        : undefined,
    oneDropWindow:
      chosenLang === 'zh' &&
      opt.isOneDrop &&
      segOneDropWindow &&
      opt.raw === segOneDropWindow.windowRaw
        ? {
            ...segOneDropWindow,
            segsBefore: 0,
            segsAfter: 0,
          }
        : undefined,
    pinnedChars: fullPinnedRecord,
  };

  const repRawLower = (opt.canonicalRaw || opt.raw).toLowerCase();
  const canSplitAroundPins =
    !isInitial &&
    chosenLang === 'zh' &&
    (!opt.isOneDrop || opt.raw.length === repChars.length * 2) &&
    decoder != null &&
    lexicon != null &&
    repChars.length >= 2 &&
    repRawLower.length === repChars.length * 2 &&
    pinnedIndices.size > 0 &&
    pinnedIndices.size < repChars.length;

  if (canSplitAroundPins) {
    const adapter = decoder!.getShuangpinAdapter();
    const quanpin = isQuanpin ? getQuanpinIndex() : null;
    const hasEvenPhysRaw = !isQuanpin && opt.raw.length === repChars.length * 2;
    const splitSegs: DecodedSegment[] = [];

    for (let ci = 0; ci < repChars.length; ci++) {
      const ch = repChars[ci];
      const rawCanonPair = repRawLower.slice(ci * 2, ci * 2 + 2);
      let sylRaw: string;
      let canonSyl: string;

      if (opt.syllables && opt.syllables.length === repChars.length && opt.syllables[ci]) {
        sylRaw = opt.syllables[ci];
        canonSyl = isQuanpin
          ? rawCanonPair
          : adapter.toCanonicalPair(sylRaw.toLowerCase()) ?? rawCanonPair;
      } else if (isQuanpin && quanpin) {
        canonSyl = rawCanonPair;
        sylRaw = quanpin.fromCanonicalSyllable(canonSyl) ?? canonSyl;
      } else if (hasEvenPhysRaw) {
        sylRaw = opt.raw.slice(ci * 2, ci * 2 + 2) || rawCanonPair;
        canonSyl = opt.canonicalRaw
          ? rawCanonPair
          : adapter.toCanonicalPair(sylRaw.toLowerCase()) ?? rawCanonPair;
      } else {
        canonSyl = rawCanonPair;
        sylRaw = adapter.fromCanonicalPair(canonSyl) ?? canonSyl;
      }

      const charEntries = lexicon!.chars[canonSyl] ?? [];
      const charAlts = Array.from(
        new Set([ch, ...charEntries.slice(0, 12).map(([c]) => c), sylRaw])
      );
      const isPinned = pinnedIndices.has(ci);
      splitSegs.push({
        ...firstReplaced,
        id: nextId(firstReplaced.id, ci),
        raw: sylRaw,
        text: ch,
        lang: 'zh',
        alternatives: charAlts,
        selectedIndex: 0,
        uncertain: false,
        userLocked: isPinned,
        spaceBefore: ci === 0 ? firstReplaced.spaceBefore : false,
        suppressedSpaceBefore:
          ci === 0 ? firstReplaced.suppressedSpaceBefore : false,
        isDictPhrase: false,
        dictPhrases: undefined,
        isOneDrop: undefined,
        oneDropWindow: undefined,
        synthesizedFromDom: undefined,
        canonicalRaw:
          isQuanpin || canonSyl !== sylRaw.toLowerCase() ? canonSyl : undefined,
        syllables: isQuanpin ? [sylRaw] : undefined,
        pinnedChars: isPinned ? { 0: ch } : undefined,
        aiResolved: false,
        aiPass2Verified: false,
        aiConfidence: undefined,
        aiHadRightContext: undefined,
        aiRightContextLen: undefined,
      });
    }

    nextSegments.splice(opt.startSegIndex, removeCount, ...splitSegs);
    const primaryPinned = splitSegs.find((s) => s.userLocked) ?? splitSegs[0];
    return {
      nextSegments,
      replacementSeg: primaryPinned,
      chosenSegments: splitSegs,
      didSplitAroundPins: true,
    };
  }

  nextSegments.splice(opt.startSegIndex, removeCount, replacementSeg);
  return {
    nextSegments,
    replacementSeg,
    chosenSegments: [replacementSeg],
    didSplitAroundPins: false,
  };
}

export interface TypedCharReading {
  ch: string;
  /** Physical syllable typed by the user (e.g. `jn` in Xiaohe, `jiao` in Quanpin). */
  raw: string;
  /** Canonical 2-char Xiaohe code (e.g. `jn` for `jiao`). */
  canonicalRaw: string;
}

/**
 * Extract per-character original typed readings from non-synthesized Chinese segments,
 * returning absolute UTF-16 offsets relative to the containing document/block text.
 */
export function extractTypedReadingsFromSegments(
  segments: ReadonlyArray<DecodedSegment>,
  spans: ReadonlyArray<RenderedSpan>,
  anchorOffset: number,
  decoder: JointDecoder | null,
  lexicon: LexiconData | null
): Array<{ absOffset: number; reading: TypedCharReading }> {
  const out: Array<{ absOffset: number; reading: TypedCharReading }> = [];
  if (!decoder) return out;
  const isQuanpin = decoder.getPinyinScheme() === 'quanpin';
  const adapter = decoder.getShuangpinAdapter();
  const quanpin = isQuanpin ? getQuanpinIndex() : null;

  for (let i = 0; i < segments.length && i < spans.length; i++) {
    const seg = segments[i];
    const sp = spans[i];
    if (!seg || !sp || seg.lang !== 'zh' || seg.synthesizedFromDom || seg.isOneDrop) continue;
    const chars = [...seg.text];
    if (chars.length === 0) continue;

    if (isQuanpin && quanpin) {
      const physSyls =
        seg.syllables && seg.syllables.length === chars.length
          ? seg.syllables
          : quanpin.alignSyllablesForText(seg.raw.toLowerCase(), seg.text, lexicon)?.syllables;
      const canonRaw =
        seg.canonicalRaw && seg.canonicalRaw.length === chars.length * 2
          ? seg.canonicalRaw.toLowerCase()
          : physSyls
            ? physSyls.map((s) => quanpin.toCanonicalSyllable(s.toLowerCase()) ?? '').join('')
            : '';
      if (canonRaw.length !== chars.length * 2) continue;
      let off = anchorOffset + sp.start;
      for (let ci = 0; ci < chars.length; ci++) {
        const ch = chars[ci];
        const c2 = canonRaw.slice(ci * 2, ci * 2 + 2);
        const rawSyl = (
          physSyls?.[ci] ??
          quanpin.fromCanonicalSyllable(c2) ??
          c2
        ).toLowerCase();
        if (c2.length === 2 && quanpin.isValidSyllable(rawSyl)) {
          out.push({ absOffset: off, reading: { ch, raw: rawSyl, canonicalRaw: c2 } });
        }
        off += ch.length;
      }
    } else {
      const rl = seg.raw.toLowerCase();
      if (rl.length !== chars.length * 2 || !adapter.isCodeString(rl) || adapter.hasIllegalPair(rl)) {
        continue;
      }
      let off = anchorOffset + sp.start;
      for (let ci = 0; ci < chars.length; ci++) {
        const ch = chars[ci];
        const pair = rl.slice(ci * 2, ci * 2 + 2);
        const canon = adapter.toCanonicalPair(pair) ?? pair;
        if (canon.length === 2) {
          out.push({ absOffset: off, reading: { ch, raw: pair, canonicalRaw: canon } });
        }
        off += ch.length;
      }
    }
  }
  return out;
}

/**
 * Migrate surviving user-pinned characters (and optionally surviving original typed readings)
 * by absolute UTF-16 offset in the post-edit block/sentence text onto a newly synthesized CJK
 * clause, splitting any multi-char synthesized segment around partial pins or partial typed
 * readings so neighbors stay unlocked for OpenJev and polyphones (e.g. `觉` typed as `jiao`)
 * never silently revert to their most common guessed reading (`jue`).
 */
export function applySurvivingPinsToSynthesizedSegments(
  segments: DecodedSegment[],
  spans: RenderedSpan[],
  anchorOffset: number,
  survivingPins: ReadonlyMap<number, string>,
  decoder: JointDecoder | null,
  lexicon: LexiconData | null,
  nextId: (baseSegId: string, charIndex: number) => string,
  survivingTypedReadings?: ReadonlyMap<number, TypedCharReading>
): DecodedSegment[] {
  const isQuanpin = decoder?.getPinyinScheme() === 'quanpin';
  const adapter = decoder?.getShuangpinAdapter();
  const quanpin = isQuanpin ? getQuanpinIndex() : null;
  const out: DecodedSegment[] = [];

  for (let i = 0; i < segments.length; i++) {
    const seg = segments[i];
    const sp = spans[i];
    if (!sp || seg.lang !== 'zh') {
      out.push(seg);
      continue;
    }

    const chars = [...seg.text];
    const pinnedInSeg = new Map<number, string>();
    const typedInSeg = new Map<number, TypedCharReading>();
    let segStartOffset = anchorOffset + sp.start;
    for (let ci = 0; ci < chars.length; ci++) {
      const ch = chars[ci];
      if (survivingPins.get(segStartOffset) === ch) {
        pinnedInSeg.set(ci, ch);
      }
      const typed = survivingTypedReadings?.get(segStartOffset);
      if (typed && typed.ch === ch) {
        typedInSeg.set(ci, typed);
      }
      segStartOffset += ch.length;
    }

    if (pinnedInSeg.size === 0 && typedInSeg.size === 0) {
      out.push({
        ...seg,
        userLocked: false,
        pinnedChars: undefined,
      });
      continue;
    }

    const rawLower = seg.raw.toLowerCase();
    const isValidTwoCharCanon =
      rawLower.length === chars.length * 2 &&
      Boolean(adapter?.isCodeString(rawLower) && !adapter.hasIllegalPair(rawLower));
    const isSynthCanonInQuanpin =
      Boolean(isQuanpin && quanpin) &&
      (Boolean(seg.synthesizedFromDom) ||
        !quanpin!.canonicalizeSequenceForText(rawLower, seg.text, lexicon)) &&
      isValidTwoCharCanon;

    const allPinnedOrNone = pinnedInSeg.size === 0 || pinnedInSeg.size === chars.length;
    const allTypedOrNone = typedInSeg.size === 0 || typedInSeg.size === chars.length;

    if (chars.length < 2 || (allPinnedOrNone && allTypedOrNone)) {
      const isAllPinned = pinnedInSeg.size === chars.length;
      const isAllTyped = typedInSeg.size === chars.length;
      const pinRec: Record<number, string> | undefined = isAllPinned
        ? Object.fromEntries(Array.from(pinnedInSeg.entries()))
        : undefined;

      if (isAllTyped) {
        const typedSyls = chars.map((_, ci) => typedInSeg.get(ci)!.raw);
        const typedCanon = chars.map((_, ci) => typedInSeg.get(ci)!.canonicalRaw).join('');
        const nextRaw = typedSyls.join('');
        const prevCanon = (
          seg.canonicalRaw ||
          (isSynthCanonInQuanpin
            ? rawLower
            : !isQuanpin && adapter && rawLower.length === chars.length * 2
              ? chars
                  .map((_, ci) => {
                    const p = rawLower.slice(ci * 2, ci * 2 + 2);
                    return adapter.toCanonicalPair(p) ?? p;
                  })
                  .join('')
              : '')
        ).toLowerCase();
        const readingChanged = typedCanon !== prevCanon;
        const rebuiltAlts = readingChanged
          ? Array.from(
              new Set([
                seg.text,
                ...(chars.length === 1
                  ? (lexicon?.chars[typedCanon] ?? []).slice(0, 12).map(([c]) => c)
                  : (lexicon?.phrases[typedCanon] ?? []).slice(0, 10).map(([w]) => w)),
                nextRaw,
              ])
            )
          : seg.alternatives;
        out.push({
          ...seg,
          raw: nextRaw,
          canonicalRaw:
            isQuanpin || typedCanon !== nextRaw.toLowerCase() ? typedCanon : undefined,
          syllables: isQuanpin ? typedSyls : undefined,
          alternatives: rebuiltAlts,
          selectedIndex: readingChanged ? 0 : seg.selectedIndex,
          isDictPhrase: readingChanged && chars.length === 1 ? false : seg.isDictPhrase,
          dictPhrases: readingChanged ? undefined : seg.dictPhrases,
          userLocked: isAllPinned,
          synthesizedFromDom: undefined,
          pinnedChars: pinRec,
          ...(readingChanged
            ? {
                aiResolved: false,
                aiPass2Verified: false,
                aiConfidence: undefined,
                aiHadRightContext: undefined,
                aiRightContextLen: undefined,
              }
            : {}),
        });
      } else if (isQuanpin && quanpin && !seg.canonicalRaw && isSynthCanonInQuanpin) {
        const mappedSyls = chars.map((_, ci) => {
          const canonSyl = rawLower.slice(ci * 2, ci * 2 + 2);
          return quanpin.fromCanonicalSyllable(canonSyl) ?? canonSyl;
        });
        out.push({
          ...seg,
          raw: mappedSyls.join(''),
          canonicalRaw: rawLower,
          syllables: mappedSyls,
          userLocked: isAllPinned,
          synthesizedFromDom: isAllPinned ? undefined : seg.synthesizedFromDom,
          pinnedChars: pinRec,
        });
      } else {
        out.push({
          ...seg,
          userLocked: isAllPinned,
          synthesizedFromDom: isAllPinned ? undefined : seg.synthesizedFromDom,
          pinnedChars: pinRec,
        });
      }
      continue;
    }

    // Partial pin or partial typed reading inside a multi-char synthesized segment: split into per-char segments
    const canonRaw = (
      seg.canonicalRaw ||
      (isSynthCanonInQuanpin
        ? rawLower
        : isQuanpin && quanpin
          ? (quanpin.canonicalizeSequenceForText(rawLower, seg.text, lexicon) ??
            (isValidTwoCharCanon ? rawLower : ''))
          : seg.raw)
    ).toLowerCase();

    if (canonRaw.length !== chars.length * 2) {
      const isAllPinned = pinnedInSeg.size > 0;
      const pinRec: Record<number, string> | undefined = isAllPinned
        ? Object.fromEntries(Array.from(pinnedInSeg.entries()))
        : undefined;
      out.push({
        ...seg,
        userLocked: isAllPinned,
        synthesizedFromDom: isAllPinned ? undefined : seg.synthesizedFromDom,
        pinnedChars: pinRec,
      });
      continue;
    }

    const physSyls =
      isQuanpin && seg.syllables?.length === chars.length
        ? seg.syllables
        : isQuanpin && quanpin && !isSynthCanonInQuanpin
          ? quanpin.alignSyllablesForText(rawLower, seg.text, lexicon)?.syllables
          : undefined;

    for (let ci = 0; ci < chars.length; ci++) {
      const ch = chars[ci];
      const typed = typedInSeg.get(ci);
      const rawPair = canonRaw.slice(ci * 2, ci * 2 + 2);
      const canonSyl = typed
        ? typed.canonicalRaw
        : !isQuanpin && adapter
          ? adapter.toCanonicalPair(rawPair) ?? rawPair
          : rawPair;
      const sylRaw = typed
        ? typed.raw
        : physSyls?.[ci] ??
          (isQuanpin && quanpin
            ? quanpin.fromCanonicalSyllable(canonSyl) ?? canonSyl
            : seg.raw.length === chars.length * 2
              ? seg.raw.slice(ci * 2, ci * 2 + 2)
              : rawPair);
      const charEntries = lexicon?.chars[canonSyl] ?? [];
      const charAlts = Array.from(
        new Set([ch, ...charEntries.slice(0, 12).map(([c]) => c), sylRaw])
      );
      const isPinned = pinnedInSeg.has(ci);
      out.push({
        ...seg,
        id: nextId(seg.id, ci),
        raw: sylRaw,
        text: ch,
        alternatives: charAlts,
        selectedIndex: 0,
        uncertain: false,
        userLocked: isPinned,
        spaceBefore: ci === 0 ? seg.spaceBefore : false,
        suppressedSpaceBefore: ci === 0 ? seg.suppressedSpaceBefore : false,
        isDictPhrase: false,
        dictPhrases: undefined,
        synthesizedFromDom: isPinned || typed ? undefined : seg.synthesizedFromDom,
        canonicalRaw:
          isQuanpin || canonSyl !== sylRaw.toLowerCase() ? canonSyl : undefined,
        syllables: isQuanpin ? [sylRaw] : undefined,
        pinnedChars: isPinned ? { 0: ch } : undefined,
        aiResolved: false,
        aiPass2Verified: false,
        aiConfidence: undefined,
        aiHadRightContext: undefined,
        aiRightContextLen: undefined,
      });
    }
  }

  return out;
}

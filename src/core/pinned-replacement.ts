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

/**
 * Migrate surviving user-pinned characters (by absolute UTF-16 offset in the post-edit
 * block/sentence text) onto a newly synthesized CJK clause, splitting any multi-char
 * synthesized segment around its pinned characters so neighbors stay unlocked for OpenJev.
 */
export function applySurvivingPinsToSynthesizedSegments(
  segments: DecodedSegment[],
  spans: RenderedSpan[],
  anchorOffset: number,
  survivingPins: ReadonlyMap<number, string>,
  decoder: JointDecoder | null,
  lexicon: LexiconData | null,
  nextId: (baseSegId: string, charIndex: number) => string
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
    let segStartOffset = anchorOffset + sp.start;
    for (let ci = 0; ci < chars.length; ci++) {
      const ch = chars[ci];
      if (survivingPins.get(segStartOffset) === ch) {
        pinnedInSeg.set(ci, ch);
      }
      segStartOffset += ch.length;
    }

    if (pinnedInSeg.size === 0) {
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

    if (pinnedInSeg.size === chars.length || chars.length < 2) {
      const pinRec: Record<number, string> = {};
      for (const [ci, ch] of pinnedInSeg) {
        pinRec[ci] = ch;
      }
      if (isQuanpin && quanpin && !seg.canonicalRaw && isSynthCanonInQuanpin) {
        const mappedSyls = chars.map((_, ci) => {
          const canonSyl = rawLower.slice(ci * 2, ci * 2 + 2);
          return quanpin.fromCanonicalSyllable(canonSyl) ?? canonSyl;
        });
        out.push({
          ...seg,
          raw: mappedSyls.join(''),
          canonicalRaw: rawLower,
          syllables: mappedSyls,
          userLocked: true,
          synthesizedFromDom: undefined,
          pinnedChars: pinRec,
        });
      } else {
        out.push({
          ...seg,
          userLocked: true,
          synthesizedFromDom: undefined,
          pinnedChars: pinRec,
        });
      }
      continue;
    }

    // Partial pin inside a multi-char synthesized segment: split into per-char segments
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
      const pinRec: Record<number, string> = {};
      for (const [ci, ch] of pinnedInSeg) {
        pinRec[ci] = ch;
      }
      out.push({
        ...seg,
        userLocked: true,
        synthesizedFromDom: undefined,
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
      const rawPair = canonRaw.slice(ci * 2, ci * 2 + 2);
      const canonSyl =
        !isQuanpin && adapter
          ? adapter.toCanonicalPair(rawPair) ?? rawPair
          : rawPair;
      const sylRaw =
        physSyls?.[ci] ??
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
  }

  return out;
}

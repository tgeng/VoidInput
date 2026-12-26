import { getShuangpinAdapter } from '../core/shuangpin';
import {
  AI_HYSTERESIS_MARGIN,
  AI_HYSTERESIS_MIN_CONFIDENCE,
  CHINESE_PUNCTUATION_MAP,
  ZH_TO_ASCII_PUNCTUATION_MAP,
  countNonPunctChars,
  countRightContextChars,
  countRightNonPunctChars,
  countSameSentenceTrailingChars,
  getBilingualHomographForScheme,
  isBilingualHomographRaw,
  isSettledAiSegment,
  mergeCandidateProbs,
  sanitizeCandidateProbs,
  sortAlternativesByAiProbs,
} from '../shared/constants';
import type {
  RescoreConfirmation,
  RescorePatch,
  RescoreRequest,
  RescoreSegmentInput,
  RescoreSpanCandidate,
  RescoreSpanPatch,
  InputSchemeId,
  SpanSegmentBreakdownItem,
} from '../shared/types';
import { getAmbiguousSegments } from './prompt';

export { isSettledAiSegment, mergeCandidateProbs, sanitizeCandidateProbs, sortAlternativesByAiProbs };

const MAX_OPENJEV_OPTIONS = 16;
export const MAX_OPENJEV_WIRE_SLOT_OPTIONS = 16;
const MAX_OPENJEV_WIRE_SPAN_OPTIONS = 10;
const MAX_OPENJEV_SLOTS = 16;
const MAX_STATE_SUMMARY_LEN = 200;
const MAX_STATE_LEFT_LEN = 240;
const LEFT_KV_STRIDE_LEN = 120;
const MAX_STATE_CONTEXT_LEN = 360;
const CONTEXT_KV_STRIDE_LEN = 140;
const MAX_STATE_HOTWORDS = 24;
const CJK_RE = /[\u4e00-\u9fff]/;
const ASCII_WORD_RE = /^[A-Za-z0-9_.-]+$/;

/**
 * Chunk-aligned tail window for LLM KV prefix cache stability:
 * Instead of sliding the window start forward by 1 char on every clause (which causes a 0% KV
 * prefix cache hit and forces full re-prefill once a paragraph exceeds `maxLen`), advance the
 * start offset only in fixed `stride` jumps so the KV cache stays 100% warm for `stride` chars!
 */
export function snapPrefixForKvCache(raw: string, maxLen: number, stride: number): string {
  if (raw.length <= maxLen || maxLen <= 0) return raw;
  const safeStride = Math.max(1, Math.min(stride, maxLen));
  const blocks = Math.ceil((raw.length - maxLen) / safeStride);
  const drop = Math.min(raw.length - 1, blocks * safeStride);
  return raw.slice(drop).trimStart();
}

function formatOpenJevState(req: RescoreRequest, sentenceLine: string): { state: string; left: string } {
  const summary = (req.pageSummary || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, MAX_STATE_SUMMARY_LEN);
  const leftRaw = (req.leftContext || '').replace(/\s+/g, ' ').trim();
  const left = snapPrefixForKvCache(leftRaw, MAX_STATE_LEFT_LEN, LEFT_KV_STRIDE_LEN);
  const ctxRaw = (req.recentContext || '').replace(/\s+/g, ' ').trim();
  const recentCtx = snapPrefixForKvCache(ctxRaw, MAX_STATE_CONTEXT_LEN, CONTEXT_KV_STRIDE_LEN);
  const keywords = Array.isArray(req.hotwords)
    ? Array.from(new Set(req.hotwords.map((w) => w.trim()).filter(Boolean)))
        .slice(0, MAX_STATE_HOTWORDS)
        .join(', ')
    : '';

  const stateLines = [
    summary ? `Page(${req.domainKind}): ${summary}` : `Page(${req.domainKind})`,
    keywords ? `Keywords: ${keywords}` : '',
    recentCtx ? `Context: ${recentCtx}` : '',
    left ? `Left: ${left}` : '',
    `Sentence: ${sentenceLine}`,
  ].filter(Boolean);

  return { state: stateLines.join('\n'), left };
}

export interface OpenJevChoiceQuestion {
  type: 'choice';
  instructions: string;
  options: string[];
  /** Optional prefix/suffix around this slot for shared-prefix direct log-likelihood scoring */
  prefix?: string;
  suffix?: string;
  /** True when the slot left boundary directly abuts preceding ASCII text with zero whitespace */
  glueLeft?: boolean;
  /** True when the slot right boundary directly abuts following ASCII text with zero whitespace */
  glueRight?: boolean;
  /** Currently selected text from Layer 1 */
  current?: string;
  /** True when Layer 1 marked this slot/span as uncertain, bilingual homograph, raw typo, or 1-drop */
  uncertain?: boolean;
  /** Optional per-syllable valid single-character options for high-perplexity phonetic beam search */
  syllables?: string[][];
}

export function getSlotBoundaryAsciiGlue(
  segments: ReadonlyArray<
    Pick<RescoreSegmentInput, 'lang' | 'text' | 'spaceBefore'> &
      Partial<Pick<RescoreSegmentInput, 'raw' | 'alternatives'>>
  >,
  leftContext: string | undefined,
  trailingContext: string | undefined,
  startIndex: number,
  endIndex: number = startIndex
): { glueLeft: boolean; glueRight: boolean } {
  const startSeg = segments[startIndex];
  const endSeg = segments[endIndex];

  const rawTrailing = trailingContext ?? '';
  const hasRightAsciiNeighbor =
    endSeg && endSeg.lang !== 'punct'
      ? endIndex + 1 < segments.length
        ? Boolean(
            segments[endIndex + 1] &&
              segments[endIndex + 1].spaceBefore !== true &&
              segments[endIndex + 1].lang !== 'punct' &&
              segments[endIndex + 1].text.length > 0 &&
              /^[A-Za-z0-9_]/.test(segments[endIndex + 1].text)
          )
        : rawTrailing.length > 0 && !/^\s/.test(rawTrailing) && /^[A-Za-z0-9_]/.test(rawTrailing)
      : false;

  let glueLeft = false;
  if (startSeg && startSeg.lang !== 'punct' && startSeg.spaceBefore !== true) {
    const startRaw = startSeg.raw ?? startSeg.text;
    const startAllLower = startRaw.length > 0 && startRaw === startRaw.toLowerCase();
    const isStandaloneAllCapsLeft = (leftAlphaTail: string): boolean =>
      !hasRightAsciiNeighbor &&
      startAllLower &&
      ((leftAlphaTail.length >= 2 && /^[A-Z]+$/.test(leftAlphaTail)) ||
        leftAlphaTail === 'I' ||
        leftAlphaTail === 'A');

    if (startIndex === 0) {
      const rawLeft = leftContext ?? '';
      if (rawLeft.length > 0 && !/\s$/.test(rawLeft) && /[A-Za-z0-9_.-]$/.test(rawLeft)) {
        const leftAlphaTail = rawLeft.match(/([A-Za-z]+)$/)?.[1] ?? '';
        glueLeft = !isStandaloneAllCapsLeft(leftAlphaTail);
      }
    } else {
      const prevSeg = segments[startIndex - 1];
      if (
        prevSeg &&
        prevSeg.lang !== 'punct' &&
        prevSeg.text.length > 0 &&
        /[A-Za-z0-9_.-]$/.test(prevSeg.text)
      ) {
        const leftAlphaTail = prevSeg.text.match(/([A-Za-z]+)$/)?.[1] ?? '';
        const startHasPromotedAsciiAlt = Boolean(
          startSeg.alternatives &&
            startSeg.raw &&
            /^[A-Za-z]+$/.test(startSeg.raw) &&
            startSeg.alternatives.some(
              (a, idx) => a === startSeg.raw && idx < startSeg.alternatives!.length - 1
            )
        );
        glueLeft =
          !isStandaloneAllCapsLeft(leftAlphaTail) &&
          (startSeg.lang === 'en' || startSeg.lang === 'raw' || startHasPromotedAsciiAlt);
      }
    }
  }

  let glueRight = false;
  if (endSeg && endSeg.lang !== 'punct') {
    if (endIndex + 1 < segments.length) {
      if (hasRightAsciiNeighbor) {
        const endRaw = endSeg.raw ?? '';
        const hasPromotedAsciiAlt = Boolean(
          endSeg.alternatives &&
            endRaw &&
            /^[A-Za-z]+$/.test(endRaw) &&
            endSeg.alternatives.some((a, idx) => a === endRaw && idx < endSeg.alternatives!.length - 1)
        );
        glueRight =
          endSeg.lang === 'en' ||
          endSeg.lang === 'raw' ||
          glueLeft ||
          hasPromotedAsciiAlt;
      }
    } else {
      glueRight = hasRightAsciiNeighbor;
    }
  }

  return { glueLeft, glueRight };
}

export interface OpenJevSystemOneRequest {
  model: string;
  state: string;
  questions: Record<string, OpenJevChoiceQuestion>;
  clause_id?: string;
}

export interface OpenJevChoiceAnswer {
  type?: string;
  answer?: string;
  choice?: string;
  value?: string;
  confidence?: number;
  probabilities?: Record<string, number>;
  beam_searched?: boolean;
}

export function cleanOptionsForSlot(
  seg: RescoreSegmentInput,
  scheme: InputSchemeId = 'xiaohe',
  options?: { allowRawAscii?: boolean }
): string[] {
  const allowRawAscii = Boolean(options?.allowRawAscii);
  // Explicit user uppercase locks typed English segments to exact capitalization;
  // swiped English words (even Shift-capitalized ones) still allow Layer 2 to compare
  // strictly within the geometrically close `swipeRescoreAlternatives` subset when provided.
  if (seg.lang === 'en' && !seg.isSwiped && /[A-Z]/.test(seg.raw)) {
    return seg.text ? [seg.text] : [];
  }
  if (seg.isSwiped && seg.swipeRescoreAlternatives !== undefined) {
    const allowed: string[] = [];
    const seenAllowed = new Set<string>();
    const pushAllowed = (cand: string | undefined) => {
      if (!cand || seenAllowed.has(cand)) return;
      if (seg.alternatives.length > 0 && !seg.alternatives.includes(cand) && cand !== seg.text) {
        return;
      }
      seenAllowed.add(cand);
      allowed.push(cand);
    };
    pushAllowed(seg.text);
    for (const alt of seg.swipeRescoreAlternatives) {
      pushAllowed(alt);
      if (allowed.length >= MAX_OPENJEV_OPTIONS) break;
    }
    return allowed;
  }
  const seen = new Set<string>();
  const rawLower = seg.raw.toLowerCase();
  const isHomograph = !seg.isSwiped && isBilingualHomographRaw(seg.raw, scheme);
  const homo = isHomograph ? getBilingualHomographForScheme(seg.raw, scheme) : undefined;
  const hasCjkOptions = seg.alternatives.some((a) => CJK_RE.test(a));
  const hasUppercaseCanonicalHomograph = Boolean(
    homo &&
      homo.en === homo.en.toUpperCase() &&
      homo.en !== rawLower &&
      seg.alternatives.includes(homo.en)
  );
  const deduped: string[] = [];

  const isExactTypedEnglish =
    !seg.isSwiped &&
    seg.lang === 'en' &&
    rawLower.length > 0 &&
    rawLower === seg.text.toLowerCase();

  for (let i = 0; i < seg.alternatives.length; i++) {
    const alt = seg.alternatives[i];
    if (!alt || seen.has(alt)) continue;
    // Never let Layer 2 replace an exact typed English dictionary word with a different English word
    // (only keep the exact English word itself plus any CJK bilingual-homograph candidates).
    if (isExactTypedEnglish && !CJK_RE.test(alt) && alt.toLowerCase() !== rawLower) {
      continue;
    }
    // Strip lowercase raw escape hatch for non-homograph Chinese slots AND for uppercase-acronym
    // bilingual homographs (e.g. 'ui' alongside 'UI'/'是', 'ai' alongside 'AI'/'爱') so lowercase raw
    // doesn't dilute probability mass against the canonical acronym and CJK choices.
    if (
      !allowRawAscii &&
      isHomograph &&
      hasCjkOptions &&
      hasUppercaseCanonicalHomograph &&
      alt === seg.raw &&
      alt === rawLower &&
      alt !== seg.text
    ) {
      continue;
    }
    // Skip raw Xiaohe manual escape hatch at tail of Chinese segments so OpenJev scores real words only
    if (
      !allowRawAscii &&
      seg.lang === 'zh' &&
      !isHomograph &&
      alt === seg.raw &&
      alt === rawLower &&
      i === seg.alternatives.length - 1
    ) {
      continue;
    }
    // Skip incomplete "zh + trailing ASCII letter" hybrid artifacts (e.g. "提么欧t")
    if (CJK_RE.test(alt) && /[A-Za-z]/.test(alt)) {
      continue;
    }
    seen.add(alt);
    deduped.push(alt);
    if (deduped.length >= MAX_OPENJEV_OPTIONS) break;
  }

  // Preserve typed ASCII option when immediately glued to ASCII left/right context
  if (
    allowRawAscii &&
    seg.lang !== 'punct' &&
    /^[A-Za-z]+$/.test(seg.raw) &&
    !seen.has(seg.raw)
  ) {
    if (deduped.length >= MAX_OPENJEV_OPTIONS) {
      const replaceIdx =
        deduped[deduped.length - 1] === seg.text ? deduped.length - 2 : deduped.length - 1;
      if (replaceIdx >= 0) deduped[replaceIdx] = seg.raw;
    } else {
      deduped.push(seg.raw);
    }
    seen.add(seg.raw);
  }

  // Always ensure Layer 1's current text is present so OpenJev can keep it if best
  if (seg.text && !deduped.includes(seg.text)) {
    if (deduped.length >= MAX_OPENJEV_OPTIONS) {
      deduped[deduped.length - 1] = seg.text;
    } else {
      deduped.push(seg.text);
    }
  }
  return deduped;
}

function joinSegmentsNatural(
  parts: string[],
  spaceBeforeFlags?: ReadonlyArray<boolean | undefined>,
  isPunctFlags?: ReadonlyArray<boolean | undefined>
): string {
  let out = '';
  for (let i = 0; i < parts.length; i++) {
    const tok = parts[i];
    if (!tok) continue;
    if (!out) {
      out = tok;
      continue;
    }
    const explicitSpace = spaceBeforeFlags?.[i];
    if (explicitSpace === true) {
      out += out.endsWith(' ') || tok.startsWith(' ') ? tok : ` ${tok}`;
      continue;
    }
    const curIsPunct = isPunctFlags?.[i] === true;
    const prevIsPunct = i > 0 && isPunctFlags?.[i - 1] === true;
    if (explicitSpace === false && (curIsPunct || prevIsPunct)) {
      out += tok;
      continue;
    }
    const prevLast = out[out.length - 1];
    const nextFirst = tok[0];
    const prevAscii = /[A-Za-z0-9_]/.test(prevLast);
    const nextAscii = /[A-Za-z0-9_]/.test(nextFirst);
    const prevZh = CJK_RE.test(prevLast);
    const nextZh = CJK_RE.test(nextFirst);
    const needSpace =
      (prevAscii && nextAscii) ||
      (prevAscii && nextZh) ||
      (prevZh && nextAscii);
    out += needSpace ? ` ${tok}` : tok;
  }
  return out;
}

function normalizeTrailingContext(trailing?: string): string {
  if (!trailing) return '';
  const hasLeadingSpace = /^\s/.test(trailing);
  const collapsed = trailing.replace(/\s+/g, ' ').trim();
  if (!collapsed) return '';
  return hasLeadingSpace ? ` ${collapsed}` : collapsed;
}

export function hasMeaningfulTrailingContext(trailing?: string): boolean {
  if (!trailing) return false;
  return CJK_RE.test(trailing) || countNonPunctChars(trailing) >= 2;
}

export interface OpenJevTargetSlot {
  seg: RescoreSegmentInput;
  index: number;
  options: string[];
}

export function capWireScoringOptions(
  options: string[],
  mustKeep: ReadonlyArray<string | undefined>,
  maxCount: number
): string[] {
  if (options.length <= maxCount) return options;
  const chosen = new Set<string>();
  for (const item of mustKeep) {
    if (item && options.includes(item) && chosen.size < maxCount) {
      chosen.add(item);
    }
  }
  for (const opt of options) {
    if (chosen.size >= maxCount) break;
    chosen.add(opt);
  }
  return options.filter((o) => chosen.has(o));
}

export interface OpenJevTargetSlotOptions {
  /** When true, ignore prior streaming `aiPass2Verified`/`isSettledAiSegment` skip checks */
  ignoreSettled?: boolean;
  /** Optional whitelist of segment indices (used for neighbor-focused Iterations 2..3) */
  targetIndexSet?: ReadonlySet<number>;
  /** Optional indices already verified at high confidence by Pass 1 (skip redundant Pass 2) */
  skipIndices?: ReadonlySet<number>;
  /** Optional hard cap on returned slots (defaults to MAX_OPENJEV_SLOTS; pass Infinity for full-sentence batching) */
  maxSlots?: number;
}

/**
 * Collect candidate slots for OpenJev System One direct-readout.
 * Uses all unlocked uncertain segments with >= 2 clean options; when `broadenToMultiAlt`
 * is true (OpenJev active), also includes unlocked non-punct Chinese/bilingual segments
 * with >= 2 real options (up to `maxSlots`, default MAX_OPENJEV_SLOTS) so OpenJev
 * can catch confident Layer 1 homophone misses without timing out on long sentences.
 */
export function getOpenJevTargetSlots(
  req: RescoreRequest,
  broadenToMultiAlt = false,
  slotOptions?: OpenJevTargetSlotOptions
): OpenJevTargetSlot[] {
  const ignoreSettled = Boolean(slotOptions?.ignoreSettled ?? req.stabilizeMode);
  const targetIndexSet = slotOptions?.targetIndexSet;
  const skipIndices = slotOptions?.skipIndices;
  const maxSlots = slotOptions?.maxSlots ?? MAX_OPENJEV_SLOTS;

  const uncertainIds = new Set(
    getAmbiguousSegments(req, { includeCasingOnlyEn: true }).map((s) => s.id)
  );
  const candidates: Array<{
    seg: RescoreSegmentInput;
    index: number;
    options: string[];
    priority: number;
  }> = [];

  const tailChars = countSameSentenceTrailingChars(req.trailingContext);
  const hasTrailingRight = hasMeaningfulTrailingContext(req.trailingContext);

  for (let i = 0; i < req.segments.length; i++) {
    if (skipIndices?.has(i)) continue;
    if (targetIndexSet && !targetIndexSet.has(i)) continue;
    const seg = req.segments[i];
    const hasCjkAlts = seg.alternatives.some((a) => CJK_RE.test(a));
    if (seg.userLocked || (seg.lang === 'raw' && !hasCjkAlts)) continue;

    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      req.segments,
      req.leftContext,
      req.trailingContext,
      i
    );
    const fullCleanOptions = cleanOptionsForSlot(seg, scheme, { allowRawAscii: glueLeft || glueRight });
    const options = capWireScoringOptions(
      fullCleanOptions,
      [seg.text, glueLeft || glueRight ? seg.raw : undefined],
      MAX_OPENJEV_WIRE_SLOT_OPTIONS
    );
    if (options.length < 2) continue;

    const hasFollowingContentSeg = req.segments
      .slice(i + 1)
      .some((s) => s.lang !== 'punct' && s.lang !== 'raw' && s.text.trim().length > 0);
    const currentRightChars = countRightContextChars(req.segments, i, tailChars);
    const canRetryPunctWithRight =
      seg.lang === 'punct' &&
      seg.aiResolved === true &&
      seg.aiHadRightContext === false &&
      (hasFollowingContentSeg
        ? countRightNonPunctChars(req.segments, i) > 0
        : hasTrailingRight);
    if (seg.lang === 'punct' && !seg.uncertain && !canRetryPunctWithRight) continue;
    const isHomograph = isBilingualHomographRaw(seg.raw, scheme);

    if (!ignoreSettled) {
      const unanchoredTrailingHomograph =
        isHomograph &&
        !hasFollowingContentSeg &&
        ((seg.aiRightContextLen ?? 0) < 5 || (seg.aiConfidence ?? 0) < 0.90);
      if (
        !unanchoredTrailingHomograph &&
        isSettledAiSegment(seg, i, req.segments.length, req.segments, scheme, tailChars)
      ) {
        continue;
      }
    }

    const isUncertain = uncertainIds.has(seg.id);
    // In OpenJev mode, also evaluate unlocked Chinese segments that have real homophone choices
    // (avoiding pure-English tokens that are already exact dictionary words unless uncertain/homograph).
    const isBroadCandidate =
      broadenToMultiAlt &&
      (seg.lang === 'zh' || isHomograph) &&
      options.some((o) => CJK_RE.test(o));
    const isRevisableAiWithRightContext =
      Boolean(seg.aiResolved) && currentRightChars > 0;

    if (
      isUncertain ||
      isHomograph ||
      isBroadCandidate ||
      isRevisableAiWithRightContext ||
      canRetryPunctWithRight ||
      (targetIndexSet !== undefined && seg.lang !== 'punct')
    ) {
      // Priority: 0 = uncertain/homograph, 1 = 2-char zh phrase (often compositional), 2 = single-char zh, 3 = other
      // Defer already Pass-2-verified slots with right context behind unverified / newly-contexted slots.
      const zhCharLen = seg.lang === 'zh' ? [...seg.text].length : 0;
      const basePriority =
        isUncertain || isHomograph
          ? 0
          : zhCharLen === 2
            ? 1
            : zhCharLen === 1
              ? 2
              : 3;
      const prevRightChars =
        seg.aiRightContextLen ?? (seg.aiHadRightContext ? currentRightChars : 0);
      const hasRightGrowth =
        currentRightChars > prevRightChars || (!seg.aiHadRightContext && currentRightChars > 0);
      const priority =
        !ignoreSettled && seg.aiPass2Verified && seg.aiHadRightContext
          ? hasRightGrowth
            ? basePriority + 2
            : basePriority + 4
          : basePriority;
      candidates.push({ seg, index: i, options, priority });
    }
  }

  if (Number.isFinite(maxSlots) && candidates.length > maxSlots) {
    candidates.sort((a, b) => a.priority - b.priority || b.index - a.index);
    candidates.length = maxSlots;
    candidates.sort((a, b) => a.index - b.index);
  }

  return candidates.map(({ seg, index, options }) => ({ seg, index, options }));
}

/**
 * Collect ALL eligible OpenJev slots in natural left-to-right order and partition them
 * into batches of at most `MAX_OPENJEV_SLOTS` (16), eliminating arbitrary slot truncation
 * on long fast-typed sentences.
 */
export function getOpenJevTargetSlotBatches(
  req: RescoreRequest,
  broadenToMultiAlt = false,
  slotOptions?: Omit<OpenJevTargetSlotOptions, 'maxSlots'>
): OpenJevTargetSlot[][] {
  const allSlots = getOpenJevTargetSlots(req, broadenToMultiAlt, {
    ...slotOptions,
    maxSlots: Number.POSITIVE_INFINITY,
  });
  if (allSlots.length === 0) return [];
  const batches: OpenJevTargetSlot[][] = [];
  for (let i = 0; i < allSlots.length; i += MAX_OPENJEV_SLOTS) {
    batches.push(allSlots.slice(i, i + MAX_OPENJEV_SLOTS));
  }
  return batches;
}

/**
 * Build a TypeSafe Jev / OpenJev `/v1/systemone` request payload for an explicit list of slots.
 */
export function buildOpenJevRequestForSlots(
  req: RescoreRequest,
  model: string,
  slots: OpenJevTargetSlot[]
): OpenJevSystemOneRequest | null {
  if (slots.length === 0) return null;

  const slotIdSet = new Set(slots.map((s) => s.seg.id));
  const renderedStateParts = req.segments.map((seg) =>
    slotIdSet.has(seg.id) ? `[${seg.id}]` : seg.text
  );
  const allSpaceFlags = req.segments.map((s) => s.spaceBefore);
  const allPunctFlags = req.segments.map((s) => s.lang === 'punct');
  const normTrailing = normalizeTrailingContext(req.trailingContext);
  let sentenceWithPlaceholders = joinSegmentsNatural(
    renderedStateParts,
    allSpaceFlags,
    allPunctFlags
  );
  if (normTrailing) {
    sentenceWithPlaceholders = sentenceWithPlaceholders
      ? `${sentenceWithPlaceholders}${normTrailing}`
      : normTrailing.trimStart();
  }
  const leftHasTrailingSpace = /\s$/.test(req.leftContext ?? '');
  const { state, left } = formatOpenJevState(req, sentenceWithPlaceholders);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const { seg, index, options } of slots) {
    const leftSegs = req.segments.slice(0, index);
    const rightSegs = req.segments.slice(index + 1);
    const clausePrefix = joinSegmentsNatural(
      leftSegs.map((s) => s.text),
      leftSegs.map((s) => s.spaceBefore),
      leftSegs.map((s) => s.lang === 'punct')
    );
    const firstLeftGluesToLeft =
      leftSegs.length > 0 &&
      !leftHasTrailingSpace &&
      !leftSegs[0].spaceBefore &&
      leftSegs[0].lang !== 'punct' &&
      /[A-Za-z0-9_.-]$/.test(left) &&
      /^[A-Za-z0-9_.-]/.test(clausePrefix);
    const fullPrefix = left
      ? firstLeftGluesToLeft
        ? `${left}${clausePrefix}`
        : joinSegmentsNatural([left, clausePrefix])
      : clausePrefix;
    const rawSuffix = joinSegmentsNatural(
      rightSegs.map((s) => s.text),
      rightSegs.map((s) => s.spaceBefore),
      rightSegs.map((s) => s.lang === 'punct')
    );

    if (seg.lang === 'punct') {
      const prefix =
        seg.spaceBefore === true &&
        (seg.text === '(' || seg.raw === '(') &&
        fullPrefix.length > 0 &&
        !fullPrefix.endsWith(' ')
          ? `${fullPrefix} `
          : fullPrefix;
      let suffix = '';
      if (rightSegs.length > 0) {
        suffix =
          rightSegs[0]?.spaceBefore === true && rawSuffix && !rawSuffix.startsWith(' ')
            ? ` ${rawSuffix}`
            : rawSuffix;
        if (normTrailing) {
          suffix = suffix ? `${suffix}${normTrailing}` : normTrailing;
        }
      } else if (normTrailing) {
        suffix = normTrailing;
      }

      questions[seg.id] = {
        type: 'choice',
        instructions: `Pick the most natural Chinese/ASCII punctuation for [${seg.id}] in this input sentence.`,
        options,
        prefix,
        suffix,
        current: seg.text,
      };
      continue;
    }

    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      req.segments,
      req.leftContext,
      req.trailingContext,
      index
    );

    // Add natural boundary spacing hints around the slot when joining Latin/CJK unless glued to ASCII
    const prefixHasAsciiTail = fullPrefix.length > 0 && ASCII_WORD_RE.test(fullPrefix[fullPrefix.length - 1]);
    const combinedSuffix = rightSegs.length > 0
      ? (normTrailing ? `${rawSuffix}${normTrailing}` : rawSuffix)
      : normTrailing.trimStart();
    const firstRightIsPunctNoSpace =
      rightSegs.length > 0 &&
      rightSegs[0].lang === 'punct' &&
      rightSegs[0].spaceBefore !== true;
    const suffixHasAsciiHead =
      !firstRightIsPunctNoSpace &&
      combinedSuffix.length > 0 &&
      /^[A-Za-z0-9_]/.test(combinedSuffix[0]);

    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    const isPrioritySlot = Boolean(
      seg.uncertain || seg.lang === 'raw' || seg.isOneDrop || isBilingualHomographRaw(seg.raw, scheme)
    );

    questions[seg.id] = {
      type: 'choice',
      instructions: `Pick the most natural Chinese/English option for [${seg.id}] in this input sentence.`,
      options,
      prefix: glueLeft ? fullPrefix : prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: glueRight ? combinedSuffix : suffixHasAsciiHead ? ` ${combinedSuffix}` : combinedSuffix,
      ...(glueLeft ? { glueLeft: true } : {}),
      ...(glueRight ? { glueRight: true } : {}),
      current: seg.text,
      ...(isPrioritySlot ? { uncertain: true } : {}),
    };
  }

  return {
    model,
    state,
    questions,
    ...(req.clauseId ? { clause_id: req.clauseId } : {}),
  };
}

/**
 * Build a TypeSafe Jev / OpenJev `/v1/systemone` request payload.
 * Wire-compatible with external OpenJev servers (`razorback16/openjev`, TypeSafe Jev)
 * while supplying `prefix`/`suffix` per slot for zero-generation shared-prefix logprob readout.
 */
export function buildOpenJevRequest(
  req: RescoreRequest,
  model: string,
  broadenToMultiAlt = false
): OpenJevSystemOneRequest | null {
  const slots = getOpenJevTargetSlots(req, broadenToMultiAlt);
  return buildOpenJevRequestForSlots(req, model, slots);
}

export interface OpenJevSlotTelemetry {
  segmentId: string;
  index: number;
  chosen: string;
  confidence?: number;
  currentProb?: number;
  top1?: string;
  top1Prob?: number;
  top2?: string;
  top2Prob?: number;
  probabilities?: Record<string, number>;
}

export interface OpenJevParseOptions {
  /** When true, bypass prior streaming Pass-2 hysteresis (used in history-free stabilize / iterative neighbor sweeps) */
  ignoreHysteresis?: boolean;
}

export interface OpenJevDetailedParseResult {
  patches: RescorePatch[];
  confirmations: RescoreConfirmation[];
  telemetry: Map<string, OpenJevSlotTelemetry>;
}

/**
 * Parse an OpenJev / TypeSafe Jev `/v1/systemone` (or `/v1/decisions`) response
 * with strict 0%-hallucination validation, calibrated confidence gating, and
 * per-slot probability telemetry for iterative refinement & joint pair scoring.
 */
export function parseOpenJevResponseDetailed(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55,
  parseOptions?: OpenJevParseOptions
): OpenJevDetailedParseResult | null {
  if (!rawJson || typeof rawJson !== 'object') return null;

  const ignoreHysteresis = Boolean(parseOptions?.ignoreHysteresis ?? req.stabilizeMode);

  const obj = rawJson as Record<string, unknown>;
  const answersMap =
    (obj.answers && typeof obj.answers === 'object' ? (obj.answers as Record<string, unknown>) : null) ??
    (obj.results && typeof obj.results === 'object' ? (obj.results as Record<string, unknown>) : null) ??
    obj;

  const segById = new Map<string, { seg: RescoreSegmentInput; index: number }>();
  for (let i = 0; i < req.segments.length; i++) {
    const seg = req.segments[i];
    segById.set(seg.id, { seg, index: i });
  }

  const patches: RescorePatch[] = [];
  const confirmations: RescoreConfirmation[] = [];
  const telemetry = new Map<string, OpenJevSlotTelemetry>();
  let sawAnyValidAnswerObj = false;

  for (const [segId, rawAnswer] of Object.entries(answersMap)) {
    const entry = segById.get(segId);
    if (!entry) continue;
    const { seg, index: segIndex } = entry;

    let chosen: string | null = null;
    let confidence: number | undefined;
    let currentProb: number | undefined;
    let probabilities: Record<string, number> | undefined;
    let beamSearched = false;

    if (typeof rawAnswer === 'string') {
      chosen = rawAnswer;
      sawAnyValidAnswerObj = true;
    } else if (rawAnswer && typeof rawAnswer === 'object') {
      const a = rawAnswer as OpenJevChoiceAnswer;
      beamSearched = a.beam_searched === true;
      const candidate =
        typeof a.answer === 'string'
          ? a.answer
          : typeof a.choice === 'string'
            ? a.choice
            : typeof a.value === 'string'
              ? a.value
              : null;
      if (candidate !== null) {
        chosen = candidate;
        sawAnyValidAnswerObj = true;
      }
      if (a.probabilities && typeof a.probabilities === 'object') {
        probabilities = a.probabilities;
      }
      if (typeof a.confidence === 'number' && Number.isFinite(a.confidence)) {
        confidence = a.confidence;
      } else if (candidate && probabilities && typeof probabilities[candidate] === 'number') {
        confidence = probabilities[candidate];
      }
      if (probabilities && typeof probabilities[seg.text] === 'number') {
        currentProb = probabilities[seg.text];
      }
    }

    if (!chosen) continue;
    if (seg.userLocked) continue; // NEVER overwrite user-locked words
    if (!seg.alternatives.includes(chosen)) continue; // 0% hallucination guard
    if (
      seg.isSwiped &&
      seg.swipeRescoreAlternatives !== undefined &&
      chosen !== seg.text &&
      !seg.swipeRescoreAlternatives.includes(chosen)
    ) {
      continue;
    }

    const cleanProbs = sanitizeCandidateProbs(probabilities, seg.alternatives);

    // Record top-2 option telemetry strictly inside seg.alternatives
    let top1: string | undefined = chosen;
    let top1Prob: number | undefined = confidence;
    let top2: string | undefined;
    let top2Prob: number | undefined;
    if (cleanProbs) {
      const ranked = Object.entries(cleanProbs).sort((a, b) => b[1] - a[1]);
      if (ranked.length >= 1) {
        top1 = ranked[0][0];
        top1Prob = ranked[0][1];
      }
      if (ranked.length >= 2) {
        top2 = ranked[1][0];
        top2Prob = ranked[1][1];
      }
    }
    telemetry.set(segId, {
      segmentId: segId,
      index: segIndex,
      chosen,
      confidence,
      currentProb,
      top1,
      top1Prob,
      top2,
      top2Prob,
      probabilities: cleanProbs,
    });

    if (chosen === seg.text) {
      const topProb = confidence ?? currentProb ?? minConfidence;
      confirmations.push({
        segmentId: segId,
        text: chosen,
        confidence: Math.round(topProb * 1000) / 1000,
        ...(cleanProbs ? { probabilities: cleanProbs } : {}),
      });
      continue;
    }

    const tailChars = countSameSentenceTrailingChars(req.trailingContext);
    const currentRightChars = countRightContextChars(req.segments, segIndex, tailChars);
    const prevRightChars =
      seg.aiRightContextLen ?? (seg.aiHadRightContext ? currentRightChars : 0);
    const hasRightGrowth =
      currentRightChars > prevRightChars || (!seg.aiHadRightContext && currentRightChars > 0);

    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    const isHomograph = isBilingualHomographRaw(seg.raw, scheme);
    const chosenIsAscii = /^[\x00-\x7F]+$/.test(chosen);
    const isCrossLangHomographFlip =
      (seg.lang === 'en' && !chosenIsAscii) || (seg.lang === 'zh' && chosenIsAscii);
    const bypassHomographHysteresis =
      isHomograph &&
      isCrossLangHomographFlip &&
      (!seg.aiHadRightContext || prevRightChars < 5) &&
      hasRightGrowth;

    // Oscillation hysteresis: once a slot was Pass-2 verified, require stronger evidence to flip
    // when right-hand context has not grown since the prior Pass-2 decision (never lock unanchored
    // bilingual homographs against cross-language flips once right-hand context arrives).
    if (!ignoreHysteresis && seg.aiPass2Verified === true && !bypassHomographHysteresis) {
      const hysteresisMin = Math.max(minConfidence, AI_HYSTERESIS_MIN_CONFIDENCE);
      if (confidence === undefined) {
        if (seg.aiHadRightContext && !hasRightGrowth) continue;
      } else {
        if (confidence < hysteresisMin) continue;
        if (
          seg.aiHadRightContext &&
          !hasRightGrowth &&
          confidence < Math.min(0.90, (seg.aiConfidence ?? 0.5) + AI_HYSTERESIS_MARGIN)
        ) {
          continue;
        }
      }
    }

    // Guard against replacing a verified multi-char dictionary phrase (e.g. "候选")
    // with a non-dictionary compositional fake pair (e.g. "侯选", "后选") unless posterior >= 0.95.
    const isNonDictFlipFromVerifiedPhrase =
      seg.lang === 'zh' &&
      [...seg.text].length >= 2 &&
      seg.isDictPhrase === true &&
      !(seg.dictPhrases?.includes(chosen));
    if (isNonDictFlipFromVerifiedPhrase && (confidence ?? 0) < 0.95) {
      continue;
    }

    const hasRightContext =
      (segIndex < req.segments.length - 1 &&
        req.segments.slice(segIndex + 1).some((s) => s.lang !== 'raw' && s.text.trim().length > 0)) ||
      Boolean(req.trailingContext?.trim());
    const isConfidentDictPhraseReplacement =
      seg.lang === 'zh' &&
      !seg.uncertain &&
      seg.isDictPhrase === true &&
      [...seg.text].length >= 2 &&
      !chosenIsAscii;
    const effectiveMinConfidence = isConfidentDictPhraseReplacement
      ? Math.max(minConfidence, 0.72)
      : seg.isSwiped
        ? Math.max(minConfidence, hasRightContext ? 0.84 : 0.90)
        : hasRightContext
          ? minConfidence
          : Math.max(minConfidence, 0.62);

    // Respect user's physical swipe trajectory: only allow OpenJev to rewrite a swiped word when
    // the alternative has overwhelming contextual probability AND a decisive margin over Top-1.
    if (seg.isSwiped) {
      const requiredSwipeMargin = hasRightContext ? 0.45 : 0.55;
      if (
        confidence === undefined ||
        confidence < effectiveMinConfidence ||
        (currentProb !== undefined && confidence - currentProb < requiredSwipeMargin)
      ) {
        continue;
      }
    }

    // Guard against unanchored drift on full-width sentence punctuation when preceding text is Chinese
    // and no right-hand text exists yet (while still allowing halfwidth recovery after pure-English reversions).
    const sentenceTail = req.leftContext.split(/[。？！?!\n]/).pop() ?? '';
    const hasPrecedingZh =
      req.segments.slice(0, segIndex).some((s) => s.lang === 'zh') ||
      /[\u4e00-\u9fff]/.test(sentenceTail);
    const isFullwidthPunctToHalfwidthWithoutRight =
      seg.lang === 'punct' &&
      !hasRightContext &&
      hasPrecedingZh &&
      !/^[\x00-\x7F]+$/.test(seg.text) &&
      /^[\x00-\x7F]+$/.test(chosen);
    if (isFullwidthPunctToHalfwidthWithoutRight) {
      if ((confidence ?? 0) < 0.90) continue;
    }

    // Require strong posterior before prematurely flipping a Chinese bilingual homograph (e.g. "是")
    // to its unspaced English acronym ("UI") when no right-hand context has arrived yet.
    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      req.segments,
      req.leftContext,
      req.trailingContext,
      segIndex
    );
    const homo = isHomograph ? getBilingualHomographForScheme(seg.raw, scheme) : undefined;
    const isUpperCanonicalAcronym = Boolean(
      homo &&
        homo.en === homo.en.toUpperCase() &&
        homo.en !== seg.raw.toLowerCase() &&
        chosen === homo.en
    );
    const isZhHomographToEnWithoutRight =
      seg.lang === 'zh' &&
      !hasRightContext &&
      !seg.spaceBefore &&
      (isUpperCanonicalAcronym || !(glueLeft || glueRight)) &&
      isHomograph &&
      /^[\x00-\x7F]+$/.test(chosen);
    if (isZhHomographToEnWithoutRight) {
      if ((confidence ?? 0) < 0.88) continue;
    }

    // Confidence gating: accept if calibrated posterior >= effectiveMinConfidence, OR when choosing
    // among multiple options the winner beats current text by >= 2.5x (>= 0.40 with right context,
    // >= 0.50 without right context).
    const strongRelativeWin =
      !seg.isSwiped &&
      !isFullwidthPunctToHalfwidthWithoutRight &&
      !isZhHomographToEnWithoutRight &&
      !isConfidentDictPhraseReplacement &&
      confidence !== undefined &&
      currentProb !== undefined &&
      currentProb > 0 &&
      confidence >= (hasRightContext ? Math.min(minConfidence, 0.40) : 0.50) &&
      confidence >= currentProb * 2.5;
    if (confidence !== undefined && confidence < effectiveMinConfidence && !strongRelativeWin) {
      continue;
    }

    patches.push({
      segmentId: segId,
      newText: chosen,
      reason: 'openjev-direct-readout',
      ...(confidence !== undefined ? { confidence: Math.round(confidence * 1000) / 1000 } : {}),
      ...(cleanProbs ? { probabilities: cleanProbs } : {}),
    });
  }

  // If the server returned an unrecognized schema with zero matching question keys, treat as failure
  if (!sawAnyValidAnswerObj && Object.keys(answersMap).length > 0 && !obj.answers && !obj.results) {
    return null;
  }

  return { patches, confirmations, telemetry };
}

/**
 * Parse an OpenJev / TypeSafe Jev `/v1/systemone` (or `/v1/decisions`) response
 * with strict 0%-hallucination validation and calibrated confidence gating.
 */
export function parseOpenJevResponse(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55,
  outConfirmations?: RescoreConfirmation[]
): RescorePatch[] | null {
  const detailed = parseOpenJevResponseDetailed(rawJson, req, minConfidence);
  if (!detailed) return null;
  if (outConfirmations) {
    outConfirmations.push(...detailed.confirmations);
  }
  return detailed.patches;
}

export function parseOpenJevResponseWithConfirmations(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55
): { patches: RescorePatch[]; confirmations: RescoreConfirmation[] } | null {
  const detailed = parseOpenJevResponseDetailed(rawJson, req, minConfidence);
  if (!detailed) return null;
  return { patches: detailed.patches, confirmations: detailed.confirmations };
}

/**
 * Build a Pass-1 OpenJev `/v1/systemone` request scoring diverse N-Best Chinese lattice spans
 * (`req.spanCandidates`) so Qwen2.5 can fix cross-boundary segmentation errors (e.g.
 * `颠覆|纸条|是` -> `点|复制|调试`, `为人|物理` -> `为|任务|里`, `冰柜|当道` -> `并|归档|到`)
 * with zero changes required on the OpenJev server.
 */
export function buildOpenJevSpanRequest(
  req: RescoreRequest,
  model: string
): OpenJevSystemOneRequest | null {
  const spans = req.spanCandidates ?? [];
  if (spans.length === 0) return null;

  const validSpans: RescoreSpanCandidate[] = [];
  for (const sp of spans) {
    if (!sp.spanId || !Array.isArray(sp.alternatives) || sp.alternatives.length < 2) continue;
    if (sp.startSegIndex < 0 || sp.endSegIndex >= req.segments.length || sp.startSegIndex > sp.endSegIndex) {
      continue;
    }
    let hasLocked = false;
    for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
      if (req.segments[k]?.userLocked) {
        hasLocked = true;
        break;
      }
    }
    if (!hasLocked) {
      validSpans.push(sp);
    }
  }
  if (validSpans.length === 0) return null;

  const sentenceFull = joinSegmentsNatural(req.segments.map((s) => s.text));
  const normTrailing = normalizeTrailingContext(req.trailingContext);
  const sentenceWithTrailing = normTrailing
    ? sentenceFull
      ? `${sentenceFull}${normTrailing}`
      : normTrailing.trimStart()
    : sentenceFull;
  const leftHasTrailingSpace = /\s$/.test(req.leftContext ?? '');
  const { state, left } = formatOpenJevState(req, sentenceWithTrailing);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const sp of validSpans) {
    const leftSegs = req.segments.slice(0, sp.startSegIndex);
    const leftSegTexts = leftSegs.map((s) => s.text);
    const rightSegTexts = req.segments.slice(sp.endSegIndex + 1).map((s) => s.text);
    const clausePrefix = joinSegmentsNatural(leftSegTexts);
    const firstLeftGluesToLeft =
      leftSegs.length > 0 &&
      !leftHasTrailingSpace &&
      !leftSegs[0].spaceBefore &&
      leftSegs[0].lang !== 'punct' &&
      /[A-Za-z0-9_.-]$/.test(left) &&
      /^[A-Za-z0-9_.-]/.test(clausePrefix);
    const fullPrefix = left
      ? firstLeftGluesToLeft
        ? `${left}${clausePrefix}`
        : joinSegmentsNatural([left, clausePrefix])
      : clausePrefix;
    const rawSuffix = joinSegmentsNatural(rightSegTexts);
    const suffix =
      rightSegTexts.length > 0
        ? normTrailing
          ? `${rawSuffix}${normTrailing}`
          : rawSuffix
        : normTrailing.trimStart();

    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      req.segments,
      req.leftContext,
      req.trailingContext,
      sp.startSegIndex,
      sp.endSegIndex
    );
    const prefixHasAsciiTail =
      fullPrefix.length > 0 && ASCII_WORD_RE.test(fullPrefix[fullPrefix.length - 1]);
    const suffixHasAsciiHead = suffix.length > 0 && ASCII_WORD_RE.test(suffix[0]);

    const dedupedSpanOpts = Array.from(new Set(sp.alternatives.filter(Boolean)));
    const asciiEscapeOpts = dedupedSpanOpts.filter((o) => /^[\x00-\x7F]+$/.test(o));
    const opts = capWireScoringOptions(
      dedupedSpanOpts,
      [sp.currentText, ...(sp.typoAlternatives ?? []), ...asciiEscapeOpts],
      MAX_OPENJEV_WIRE_SPAN_OPTIONS
    );
    if (sp.currentText && !opts.includes(sp.currentText)) {
      if (opts.length >= MAX_OPENJEV_WIRE_SPAN_OPTIONS) opts[opts.length - 1] = sp.currentText;
      else opts.push(sp.currentText);
    }
    if (opts.length < 2) continue;

    const isPrioritySpan = Boolean(sp.isOneDropSpan || (sp.typoAlternatives && sp.typoAlternatives.length > 0));
    const hasValidSyllables =
      Array.isArray(sp.syllableChars) &&
      sp.syllableChars.length >= 2 &&
      sp.syllableChars.every((list) => Array.isArray(list) && list.length > 0);
    questions[sp.spanId] = {
      type: 'choice',
      instructions: `Pick the most natural Chinese phrase/segmentation for [${sp.spanId}] in this input sentence.`,
      options: opts,
      prefix: glueLeft ? fullPrefix : prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: glueRight ? suffix : suffixHasAsciiHead ? ` ${suffix}` : suffix,
      ...(glueLeft ? { glueLeft: true } : {}),
      ...(glueRight ? { glueRight: true } : {}),
      current: sp.currentText,
      ...(isPrioritySpan ? { uncertain: true } : {}),
      ...(hasValidSyllables ? { syllables: sp.syllableChars } : {}),
    };
  }

  if (Object.keys(questions).length === 0) return null;

  return {
    model,
    state,
    questions,
    ...(req.clauseId ? { clause_id: req.clauseId } : {}),
  };
}

/**
 * Parse Pass-1 OpenJev N-Best span responses with strict 0%-hallucination validation,
 * userLocked protection, and calibrated confidence / relative-lead gating.
 */
function breaksVerifiedDictPhraseIntoNonDict(
  curSegs: SpanSegmentBreakdownItem[] | undefined,
  newSegs: SpanSegmentBreakdownItem[] | undefined,
  sourceSegments?: RescoreSegmentInput[]
): { broken: boolean; allBrokenUncertain: boolean } {
  if (!curSegs || !newSegs || curSegs.length === 0 || newSegs.length === 0) {
    return { broken: false, allBrokenUncertain: false };
  }
  const newVerifiedSpans: Array<{ start: number; end: number }> = [];
  let nOff = 0;
  for (const ns of newSegs) {
    const nLen = [...ns.text].length;
    if (ns.isDictPhrase && nLen >= 2) {
      newVerifiedSpans.push({ start: nOff, end: nOff + nLen });
    }
    nOff += nLen;
  }
  const sourceMatchesCur =
    Array.isArray(sourceSegments) && sourceSegments.length === curSegs.length;
  let broken = false;
  let allBrokenUncertain = sourceMatchesCur;
  let cOff = 0;
  for (let i = 0; i < curSegs.length; i++) {
    const cs = curSegs[i];
    const cLen = [...cs.text].length;
    if (cs.isDictPhrase && cLen >= 2) {
      const cStart = cOff;
      const cEnd = cOff + cLen;
      const newTextSlice = newSegs.map((s) => s.text).join('').slice(cStart, cEnd);
      const hasOverlappingNewDict = newVerifiedSpans.some(
        (nv) => nv.start < cEnd && nv.end > cStart
      );
      if (newTextSlice !== cs.text && !hasOverlappingNewDict) {
        broken = true;
        if (!sourceMatchesCur || !sourceSegments![i]?.uncertain) {
          allBrokenUncertain = false;
        }
      }
    }
    cOff += cLen;
  }
  return { broken, allBrokenUncertain: broken && allBrokenUncertain };
}

export function parseOpenJevSpanResponse(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55
): RescoreSpanPatch[] | null {
  if (!rawJson || typeof rawJson !== 'object') return null;

  const obj = rawJson as Record<string, unknown>;
  const answersMap =
    (obj.answers && typeof obj.answers === 'object' ? (obj.answers as Record<string, unknown>) : null) ??
    (obj.results && typeof obj.results === 'object' ? (obj.results as Record<string, unknown>) : null) ??
    obj;

  const spanById = new Map<string, RescoreSpanCandidate>();
  for (const sp of req.spanCandidates ?? []) {
    spanById.set(sp.spanId, sp);
  }

  const patches: RescoreSpanPatch[] = [];
  let sawAnyValidAnswerObj = false;

  for (const [spanId, rawAnswer] of Object.entries(answersMap)) {
    const sp = spanById.get(spanId);
    if (!sp) continue;

    let chosen: string | null = null;
    let confidence: number | undefined;
    let currentProb: number | undefined;
    let probabilities: Record<string, number> | undefined;
    let beamSearched = false;

    if (typeof rawAnswer === 'string') {
      chosen = rawAnswer;
      sawAnyValidAnswerObj = true;
    } else if (rawAnswer && typeof rawAnswer === 'object') {
      const a = rawAnswer as OpenJevChoiceAnswer;
      beamSearched = a.beam_searched === true;
      const candidate =
        typeof a.answer === 'string'
          ? a.answer
          : typeof a.choice === 'string'
            ? a.choice
            : typeof a.value === 'string'
              ? a.value
              : null;
      if (candidate !== null) {
        chosen = candidate;
        sawAnyValidAnswerObj = true;
      }
      if (a.probabilities && typeof a.probabilities === 'object') {
        const extraAllowed = new Set<string>(sp.alternatives);
        if (Array.isArray(sp.syllableChars) && sp.syllableChars.length > 0) {
          for (const optKey of Object.keys(a.probabilities)) {
            const optChars = [...optKey];
            if (
              optChars.length === sp.syllableChars.length &&
              optChars.every((ch, idx) => sp.syllableChars![idx].includes(ch))
            ) {
              extraAllowed.add(optKey);
            }
          }
        }
        probabilities = sanitizeCandidateProbs(a.probabilities, Array.from(extraAllowed));
      }
      if (typeof a.confidence === 'number' && Number.isFinite(a.confidence)) {
        confidence = a.confidence;
      } else if (candidate && a.probabilities && typeof a.probabilities[candidate] === 'number') {
        confidence = a.probabilities[candidate];
      }
      if (a.probabilities && typeof a.probabilities[sp.currentText] === 'number') {
        currentProb = a.probabilities[sp.currentText];
      }
    }

    if (!chosen) continue;
    const chosenChars = [...chosen];
    const inOriginalAlts = sp.alternatives.includes(chosen);
    const matchesPhoneticSyllables =
      !inOriginalAlts &&
      Array.isArray(sp.syllableChars) &&
      sp.syllableChars.length > 0 &&
      chosenChars.length === sp.syllableChars.length &&
      chosenChars.every((ch, idx) => sp.syllableChars![idx].includes(ch));
    if (!inOriginalAlts && !matchesPhoneticSyllables) continue; // 0% hallucination guard
    if (chosen === sp.currentText) continue; // No-op

    let chosenSegments: SpanSegmentBreakdownItem[] | undefined = sp.alternativeSegments?.[chosen];
    if (
      !chosenSegments &&
      matchesPhoneticSyllables &&
      Array.isArray(sp.syllableRaws) &&
      sp.syllableRaws.length === chosenChars.length
    ) {
      chosenSegments = chosenChars.map((ch, idx) => {
        const alts = sp.syllableChars?.[idx]
          ? Array.from(new Set([ch, ...sp.syllableChars[idx]])).slice(0, 16)
          : [ch];
        return {
          raw: sp.syllableRaws![idx],
          text: ch,
          isDictPhrase: false,
          alternatives: alts,
          ...(sp.syllableCanonicalRaws?.[idx]
            ? { canonicalRaw: sp.syllableCanonicalRaws[idx] }
            : {}),
        };
      });
    } else if (
      chosenSegments &&
      Array.isArray(sp.syllableChars) &&
      chosenChars.length === sp.syllableChars.length &&
      chosenSegments.map((item) => item.text).join('') === chosen
    ) {
      let charCursor = 0;
      let canAlignChars = true;
      const enriched = chosenSegments.map((item) => {
        const itemChars = [...item.text];
        const startChar = charCursor;
        charCursor += itemChars.length;
        if (Array.isArray(item.alternatives) && item.alternatives.length > 0) {
          return item;
        }
        if (itemChars.length === 1 && startChar < sp.syllableChars!.length) {
          return {
            ...item,
            alternatives: Array.from(
              new Set([item.text, ...sp.syllableChars![startChar]])
            ).slice(0, 16),
          };
        }
        if (itemChars.length >= 2) {
          if (item.dictPhrases && item.dictPhrases.length > 0) {
            return {
              ...item,
              alternatives: Array.from(new Set([item.text, ...item.dictPhrases])).slice(0, 16),
            };
          }
          return item;
        }
        canAlignChars = false;
        return item;
      });
      if (canAlignChars && charCursor === chosenChars.length) {
        chosenSegments = enriched;
      }
    }

    // Skip if any segment inside the span is userLocked
    let anyLocked = false;
    for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
      if (req.segments[k]?.userLocked) {
        anyLocked = true;
        break;
      }
    }
    if (anyLocked) continue;

    const hasRightContext =
      (sp.endSegIndex < req.segments.length - 1 &&
        req.segments.slice(sp.endSegIndex + 1).some((s) => s.lang !== 'raw' && s.text.trim().length > 0)) ||
      Boolean(req.trailingContext?.trim());
    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    let allSpanSegsVerified = false;
    for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
      const spanSeg = req.segments[k];
      if (spanSeg?.aiPass2Verified && (spanSeg.aiConfidence ?? 0) >= 0.85) {
        allSpanSegsVerified = true;
      } else {
        allSpanSegsVerified = false;
        break;
      }
    }
    const isSingleVerifiedDictReplacement =
      allSpanSegsVerified &&
      !sp.isOneDropSpan &&
      req.segments.slice(sp.startSegIndex, sp.endSegIndex + 1).some(
        (s) => s.lang === 'zh' && isBilingualHomographRaw(s.raw, scheme)
      );
    const brokenCheck = !sp.isOneDropSpan
      ? breaksVerifiedDictPhraseIntoNonDict(
          sp.alternativeSegments?.[sp.currentText],
          chosenSegments,
          req.segments.slice(sp.startSegIndex, sp.endSegIndex + 1)
        )
      : { broken: false, allBrokenUncertain: false };
    const breaksDictPhrase = brokenCheck.broken;
    const hasUncertainInsideMultiSegSpan =
      breaksDictPhrase && sp.startSegIndex < sp.endSegIndex && brokenCheck.allBrokenUncertain;
    const isTypoAlt = Boolean(sp.typoAlternatives?.includes(chosen));
    const effectiveMinConfidence = isTypoAlt
      ? Math.max(minConfidence, 0.72)
      : breaksDictPhrase
        ? hasUncertainInsideMultiSegSpan
          ? Math.max(minConfidence, 0.68)
          : Math.max(minConfidence, 0.80)
        : isSingleVerifiedDictReplacement
          ? Math.max(minConfidence, 0.72)
          : hasRightContext
            ? minConfidence
            : Math.max(minConfidence, 0.62);
    const strongRelativeWin = isTypoAlt
      ? confidence !== undefined &&
        currentProb !== undefined &&
        currentProb > 0 &&
        confidence >= 0.65 &&
        confidence >= currentProb * 4.0
      : !breaksDictPhrase &&
        !isSingleVerifiedDictReplacement &&
        confidence !== undefined &&
        currentProb !== undefined &&
        currentProb > 0 &&
        confidence >= (hasRightContext ? Math.min(minConfidence, 0.40) : 0.50) &&
        confidence >= currentProb * 2.5;
    if (confidence !== undefined && confidence < effectiveMinConfidence && !strongRelativeWin) {
      continue;
    }

    patches.push({
      spanId,
      startSegIndex: sp.startSegIndex,
      endSegIndex: sp.endSegIndex,
      newText: chosen,
      newSegments: chosenSegments,
      reason: 'openjev-nbest-lattice',
      ...(beamSearched ? { beamSearched: true } : {}),
      ...(confidence !== undefined ? { confidence: Math.round(confidence * 1000) / 1000 } : {}),
      ...(probabilities ? { probabilities } : {}),
    });
  }

  if (!sawAnyValidAnswerObj && Object.keys(answersMap).length > 0 && !obj.answers && !obj.results) {
    return null;
  }

  return patches;
}

export function normalizeSpanPatchItems(
  items: SpanSegmentBreakdownItem[],
  usesSemicolon = false
): SpanSegmentBreakdownItem[] {
  const normalized: SpanSegmentBreakdownItem[] = [];
  const fourCharCodeRe = usesSemicolon ? /^[a-z;]{4}$/ : /^[a-z]{4}$/;
  for (const item of items) {
    const rawLower = item.raw.toLowerCase();
    const chars = [...item.text];
    if (
      item.isDictPhrase === false &&
      fourCharCodeRe.test(rawLower) &&
      chars.length === 2 &&
      !/^[\x00-\x7F]+$/.test(item.text)
    ) {
      normalized.push({ raw: item.raw.slice(0, 2), text: chars[0] });
      normalized.push({ raw: item.raw.slice(2, 4), text: chars[1] });
    } else {
      normalized.push(item);
    }
  }
  return normalized;
}

/**
 * Apply Pass-1 `spanPatches` to a `RescoreRequest` in-flight so Pass 2 per-slot
 * evaluation can run immediately on the rewritten segments without waiting for
 * another controller round-trip or idle window.
 */
export function applySpanPatchesToRequest(
  req: RescoreRequest,
  spanPatches: RescoreSpanPatch[]
): {
  nextReq: RescoreRequest;
  hasRichAlternatives: boolean;
  hasUnenrichedReplacement: boolean;
  appliedSpans: RescoreSpanPatch[];
  origSegmentIndices: number[];
  beamVerifiedIndices: Set<number>;
} | null {
  if (!spanPatches || spanPatches.length === 0) return null;
  const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
  const nextSegments: RescoreSegmentInput[] = req.segments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
  }));
  const origSegmentIndices = req.segments.map((_, idx) => idx);
  const sorted = [...spanPatches].sort((a, b) => b.startSegIndex - a.startSegIndex);
  let lastTouchedStart = Infinity;
  const appliedSpans: RescoreSpanPatch[] = [];
  const beamVerifiedSet = new WeakSet<RescoreSegmentInput>();
  const oneDropSpanIds = new Set(
    (req.spanCandidates ?? []).filter((c) => c.isOneDropSpan).map((c) => c.spanId)
  );
  let hasRichAlternatives = false;
  let hasUnenrichedReplacement = false;

  for (const sp of sorted) {
    if (
      sp.startSegIndex < 0 ||
      sp.endSegIndex >= nextSegments.length ||
      sp.startSegIndex > sp.endSegIndex ||
      sp.endSegIndex >= lastTouchedStart
    ) {
      continue;
    }
    let hasLocked = false;
    let origRaw = '';
    let origText = '';
    for (let k = sp.startSegIndex; k <= sp.endSegIndex; k++) {
      const seg = nextSegments[k];
      if (seg.userLocked) {
        hasLocked = true;
        break;
      }
      origRaw += seg.raw;
      origText += seg.text;
    }
    if (hasLocked || !sp.newText || sp.newText === origText) continue;

    const validBreakdown =
      Array.isArray(sp.newSegments) &&
      sp.newSegments.length > 0 &&
      sp.newSegments.map((s) => s.text).join('') === sp.newText &&
      sp.newSegments.map((s) => s.raw).join('').toLowerCase() === origRaw.toLowerCase();

    const rawItems: SpanSegmentBreakdownItem[] = validBreakdown
      ? sp.newSegments!
      : [{ raw: origRaw, text: sp.newText }];
    const isQuanpin = req.settings?.pinyinScheme === 'quanpin';
    const usesSemicolon = isQuanpin
      ? false
      : getShuangpinAdapter(req.settings?.pinyinScheme ?? 'xiaohe').usesSemicolon;
    const items = isQuanpin ? rawItems : normalizeSpanPatchItems(rawItems, usesSemicolon);
    if (items.length !== rawItems.length) {
      hasUnenrichedReplacement = true;
    }
    const replacementSegs: RescoreSegmentInput[] = items.map((item) => {
      const hasPreAttachedAlts =
        Array.isArray(item.alternatives) && item.alternatives.length > 0;
      if (!hasPreAttachedAlts) {
        hasUnenrichedReplacement = true;
      }
      const alts = hasPreAttachedAlts
        ? Array.from(new Set([item.text, ...item.alternatives!]))
        : [item.text];
      if (alts.length > 1) hasRichAlternatives = true;
      const isPunctSeg =
        Boolean(CHINESE_PUNCTUATION_MAP[item.raw] || ZH_TO_ASCII_PUNCTUATION_MAP[item.raw]) ||
        (items.length === 1 &&
          sp.startSegIndex === sp.endSegIndex &&
          nextSegments[sp.startSegIndex]?.lang === 'punct');
      const segObj: RescoreSegmentInput = {
        id: 'tmp',
        raw: item.raw,
        text: item.text,
        alternatives: alts,
        uncertain: alts.length > 1,
        userLocked: false,
        lang: isPunctSeg ? 'punct' : /^[\x00-\x7F]+$/.test(item.text) ? 'en' : 'zh',
        aiResolved: true,
        aiPass2Verified: false,
        aiConfidence: sp.confidence,
        aiHadRightContext: false,
        ...(item.isDictPhrase !== undefined ? { isDictPhrase: item.isDictPhrase } : {}),
        ...(item.dictPhrases && item.dictPhrases.length > 0
          ? { dictPhrases: item.dictPhrases }
          : {}),
        ...(item.isOneDrop ? { isOneDrop: true } : {}),
        ...(item.canonicalRaw ? { canonicalRaw: item.canonicalRaw } : {}),
      };
      if (
        sp.beamSearched &&
        !oneDropSpanIds.has(sp.spanId) &&
        (sp.confidence ?? 0) >= 0.985 &&
        segObj.lang === 'zh' &&
        !segObj.isOneDrop &&
        !isBilingualHomographRaw(segObj.raw, scheme)
      ) {
        beamVerifiedSet.add(segObj);
      }
      return segObj;
    });

    const spliceCount = sp.endSegIndex - sp.startSegIndex + 1;
    nextSegments.splice(sp.startSegIndex, spliceCount, ...replacementSegs);
    origSegmentIndices.splice(sp.startSegIndex, spliceCount, ...replacementSegs.map(() => -1));
    lastTouchedStart = sp.startSegIndex;
    appliedSpans.push(sp);
  }

  if (appliedSpans.length === 0) return null;

  const beamVerifiedIndices = new Set<number>();
  for (let i = 0; i < nextSegments.length; i++) {
    nextSegments[i].id = `seg-${i}`;
    if (beamVerifiedSet.has(nextSegments[i])) {
      beamVerifiedIndices.add(i);
    }
    if (nextSegments[i].aiResolved && !nextSegments[i].aiPass2Verified) {
      const rightLen = countRightNonPunctChars(nextSegments, i);
      nextSegments[i].aiHadRightContext = rightLen > 0;
      nextSegments[i].aiRightContextLen = rightLen;
    }
  }

  return {
    nextReq: {
      ...req,
      segments: nextSegments,
      skipSpanResegment: true,
    },
    hasRichAlternatives,
    hasUnenrichedReplacement,
    appliedSpans: appliedSpans.reverse(),
    origSegmentIndices,
    beamVerifiedIndices,
  };
}

/**
 * Apply Pass-2 patches & confirmations onto a cloned `RescoreRequest` in memory
 * so subsequent batches, neighbor iterations, and joint pair scoring see the freshly
 * corrected `prefix` and `suffix` context without touching the DOM.
 */
export function applyPatchesToRequestInMemory(
  req: RescoreRequest,
  patches: RescorePatch[],
  confirmations?: RescoreConfirmation[]
): { nextReq: RescoreRequest; changedIndices: Set<number> } {
  const nextSegments: RescoreSegmentInput[] = req.segments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
  }));
  const segIndexById = new Map<string, number>();
  for (let i = 0; i < nextSegments.length; i++) {
    segIndexById.set(nextSegments[i].id, i);
  }

  const changedIndices = new Set<number>();
  const evaluatedIndices = new Set<number>();
  for (const patch of patches) {
    const idx = segIndexById.get(patch.segmentId);
    if (idx === undefined) continue;
    const seg = nextSegments[idx];
    if (seg.userLocked) continue;
    if (!seg.alternatives.includes(patch.newText)) continue;
    if (seg.text !== patch.newText) {
      seg.text = patch.newText;
      if (seg.lang !== 'punct') {
        seg.lang = /^[\x00-\x7F]+$/.test(patch.newText) ? 'en' : 'zh';
      }
      if (seg.lang !== 'zh') {
        seg.isOneDrop = undefined;
        seg.canonicalRaw = undefined;
        seg.isDictPhrase = undefined;
        seg.dictPhrases = undefined;
      }
      changedIndices.add(idx);
    }
    seg.aiResolved = true;
    seg.aiPass2Verified = true;
    if (patch.confidence !== undefined) {
      seg.aiConfidence = patch.confidence;
    }
    evaluatedIndices.add(idx);
  }

  if (confirmations) {
    for (const conf of confirmations) {
      const idx = segIndexById.get(conf.segmentId);
      if (idx === undefined) continue;
      const seg = nextSegments[idx];
      if (seg.userLocked || seg.text !== conf.text) continue;
      seg.aiResolved = true;
      seg.aiPass2Verified = true;
      seg.aiConfidence = conf.confidence;
      evaluatedIndices.add(idx);
    }
  }

  const tailChars = countSameSentenceTrailingChars(req.trailingContext);
  for (const i of evaluatedIndices) {
    const seg = nextSegments[i];
    if (!seg || !seg.aiResolved) continue;
    const rightChars = countRightContextChars(nextSegments, i, tailChars);
    seg.aiHadRightContext = rightChars > 0;
    seg.aiRightContextLen = rightChars;
  }

  return {
    nextReq: {
      ...req,
      segments: nextSegments,
    },
    changedIndices,
  };
}

const MAX_JOINT_PAIRS = 4;

export interface OpenJevJointPairMeta {
  pairId: string;
  leftIndex: number;
  rightIndex: number;
  leftSegId: string;
  rightSegId: string;
  currentJoined: string;
  optionMap: Map<string, [string, string]>;
}

function pickTop2OptionsForJoint(
  seg: RescoreSegmentInput,
  scheme: InputSchemeId,
  tel?: OpenJevSlotTelemetry,
  options?: { allowRawAscii?: boolean }
): string[] {
  const clean = cleanOptionsForSlot(seg, scheme, options);
  if (clean.length < 2) return clean;
  const out: string[] = [seg.text];
  const rankedAlts: string[] = [];
  if (tel?.probabilities) {
    for (const [opt] of Object.entries(tel.probabilities).sort((a, b) => b[1] - a[1])) {
      if (opt !== seg.text && clean.includes(opt) && !rankedAlts.includes(opt)) {
        rankedAlts.push(opt);
      }
    }
  }
  if (tel?.top1 && tel.top1 !== seg.text && clean.includes(tel.top1) && !rankedAlts.includes(tel.top1)) {
    rankedAlts.unshift(tel.top1);
  }
  if (tel?.top2 && tel.top2 !== seg.text && clean.includes(tel.top2) && !rankedAlts.includes(tel.top2)) {
    rankedAlts.push(tel.top2);
  }
  for (const opt of clean) {
    if (opt !== seg.text && !rankedAlts.includes(opt)) {
      rankedAlts.push(opt);
    }
  }
  if (rankedAlts.length > 0) {
    out.push(rankedAlts[0]);
  }
  return out;
}

/**
 * Build a wire-compatible `/v1/systemone` request scoring coupled adjacent 2-slot pairs
 * (`2 × 2 = 4` joint options) so OpenJev can escape local optima where neither single-slot
 * coordinate-ascent flip wins alone, and cleanly resolve adjacent oscillating slots.
 */
export function buildOpenJevJointPairRequest(
  req: RescoreRequest,
  model: string,
  telemetryMap: ReadonlyMap<string, OpenJevSlotTelemetry>,
  oscillatingSlotIds?: ReadonlySet<string>
): { payload: OpenJevSystemOneRequest; pairMetas: OpenJevJointPairMeta[] } | null {
  if (req.segments.length < 2) return null;
  const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';

  interface CandidatePair {
    leftIndex: number;
    rightIndex: number;
    priority: number;
    meta: OpenJevJointPairMeta;
    options: string[];
  }

  const candidates: CandidatePair[] = [];
  for (let i = 0; i < req.segments.length - 1; i++) {
    const segA = req.segments[i];
    const segB = req.segments[i + 1];
    if (segA.userLocked || segB.userLocked) continue;
    if (segA.lang === 'punct' || segA.lang === 'raw' || segB.lang === 'punct' || segB.lang === 'raw') {
      continue;
    }

    const telA = telemetryMap.get(segA.id);
    const telB = telemetryMap.get(segB.id);
    const isOscillating = Boolean(
      oscillatingSlotIds?.has(segA.id) || oscillatingSlotIds?.has(segB.id)
    );

    const probA = telA?.top1Prob ?? telA?.confidence;
    const probB = telB?.top1Prob ?? telB?.confidence;
    const marginA =
      telA?.top1Prob !== undefined && telA?.top2Prob !== undefined
        ? telA.top1Prob - telA.top2Prob
        : probA !== undefined
          ? probA - (1 - probA)
          : 1;
    const marginB =
      telB?.top1Prob !== undefined && telB?.top2Prob !== undefined
        ? telB.top1Prob - telB.top2Prob
        : probB !== undefined
          ? probB - (1 - probB)
          : 1;

    const aAmbiguous = probA !== undefined && (probA < 0.85 || marginA < 0.45);
    const bAmbiguous = probB !== undefined && (probB < 0.85 || marginB < 0.45);
    const coupledLowConfidence =
      aAmbiguous && bAmbiguous && Math.min(probA!, probB!) < 0.80 && Math.max(probA!, probB!) < 0.90;

    if (!isOscillating && !coupledLowConfidence) continue;

    const glueA = getSlotBoundaryAsciiGlue(req.segments, req.leftContext, req.trailingContext, i);
    const glueB = getSlotBoundaryAsciiGlue(req.segments, req.leftContext, req.trailingContext, i + 1);
    const optsA = pickTop2OptionsForJoint(segA, scheme, telA, {
      allowRawAscii: glueA.glueLeft || glueA.glueRight,
    });
    const optsB = pickTop2OptionsForJoint(segB, scheme, telB, {
      allowRawAscii: glueB.glueLeft || glueB.glueRight,
    });
    if (optsA.length < 2 || optsB.length < 2) continue;

    const optionMap = new Map<string, [string, string]>();
    const options: string[] = [];
    const currentJoined = joinSegmentsNatural(
      [segA.text, segB.text],
      [false, segB.spaceBefore],
      [false, false]
    );
    optionMap.set(currentJoined, [segA.text, segB.text]);
    options.push(currentJoined);

    for (const a of optsA) {
      for (const b of optsB) {
        if (a === segA.text && b === segB.text) continue;
        const joined = joinSegmentsNatural(
          [a, b],
          [false, segB.spaceBefore],
          [false, false]
        );
        if (!optionMap.has(joined)) {
          optionMap.set(joined, [a, b]);
          options.push(joined);
        }
      }
    }
    if (options.length < 2) continue;

    const minProb = Math.min(probA ?? 0.5, probB ?? 0.5);
    const priority = (isOscillating ? -10 : 0) + minProb;
    candidates.push({
      leftIndex: i,
      rightIndex: i + 1,
      priority,
      options,
      meta: {
        pairId: `joint:${i}:${i + 1}`,
        leftIndex: i,
        rightIndex: i + 1,
        leftSegId: segA.id,
        rightSegId: segB.id,
        currentJoined,
        optionMap,
      },
    });
  }

  if (candidates.length === 0) return null;

  // Greedily pick non-overlapping highest-priority pairs (up to MAX_JOINT_PAIRS)
  candidates.sort((a, b) => a.priority - b.priority || a.leftIndex - b.leftIndex);
  const selected: CandidatePair[] = [];
  const usedIndices = new Set<number>();
  for (const cand of candidates) {
    if (selected.length >= MAX_JOINT_PAIRS) break;
    if (usedIndices.has(cand.leftIndex) || usedIndices.has(cand.rightIndex)) continue;
    usedIndices.add(cand.leftIndex);
    usedIndices.add(cand.rightIndex);
    selected.push(cand);
  }
  if (selected.length === 0) return null;
  selected.sort((a, b) => a.leftIndex - b.leftIndex);

  const pairByLeft = new Map<number, CandidatePair>();
  for (const p of selected) pairByLeft.set(p.leftIndex, p);

  const renderedParts: string[] = [];
  const renderedSpaces: Array<boolean | undefined> = [];
  const renderedPuncts: boolean[] = [];
  for (let i = 0; i < req.segments.length; i++) {
    const p = pairByLeft.get(i);
    if (p) {
      renderedParts.push(`[${p.meta.pairId}]`);
      renderedSpaces.push(req.segments[i].spaceBefore);
      renderedPuncts.push(false);
      i++; // skip rightIndex
    } else {
      renderedParts.push(req.segments[i].text);
      renderedSpaces.push(req.segments[i].spaceBefore);
      renderedPuncts.push(req.segments[i].lang === 'punct');
    }
  }
  const normTrailing = normalizeTrailingContext(req.trailingContext);
  let sentenceWithPlaceholders = joinSegmentsNatural(renderedParts, renderedSpaces, renderedPuncts);
  if (normTrailing) {
    sentenceWithPlaceholders = sentenceWithPlaceholders
      ? `${sentenceWithPlaceholders}${normTrailing}`
      : normTrailing.trimStart();
  }
  const leftHasTrailingSpace = /\s$/.test(req.leftContext ?? '');
  const { state, left } = formatOpenJevState(req, sentenceWithPlaceholders);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const cand of selected) {
    const leftSegs = req.segments.slice(0, cand.leftIndex);
    const rightSegs = req.segments.slice(cand.rightIndex + 1);
    const clausePrefix = joinSegmentsNatural(
      leftSegs.map((s) => s.text),
      leftSegs.map((s) => s.spaceBefore),
      leftSegs.map((s) => s.lang === 'punct')
    );
    const firstLeftGluesToLeft =
      leftSegs.length > 0 &&
      !leftHasTrailingSpace &&
      !leftSegs[0].spaceBefore &&
      leftSegs[0].lang !== 'punct' &&
      /[A-Za-z0-9_.-]$/.test(left) &&
      /^[A-Za-z0-9_.-]/.test(clausePrefix);
    const fullPrefix = left
      ? firstLeftGluesToLeft
        ? `${left}${clausePrefix}`
        : joinSegmentsNatural([left, clausePrefix])
      : clausePrefix;
    const rawSuffix = joinSegmentsNatural(
      rightSegs.map((s) => s.text),
      rightSegs.map((s) => s.spaceBefore),
      rightSegs.map((s) => s.lang === 'punct')
    );
    const { glueLeft, glueRight } = getSlotBoundaryAsciiGlue(
      req.segments,
      req.leftContext,
      req.trailingContext,
      cand.leftIndex,
      cand.rightIndex
    );
    const prefixHasAsciiTail =
      fullPrefix.length > 0 && ASCII_WORD_RE.test(fullPrefix[fullPrefix.length - 1]);
    const combinedSuffix =
      rightSegs.length > 0
        ? normTrailing
          ? `${rawSuffix}${normTrailing}`
          : rawSuffix
        : normTrailing.trimStart();
    const firstRightIsPunctNoSpace =
      rightSegs.length > 0 &&
      rightSegs[0].lang === 'punct' &&
      rightSegs[0].spaceBefore !== true;
    const suffixHasAsciiHead =
      !firstRightIsPunctNoSpace &&
      combinedSuffix.length > 0 &&
      /^[A-Za-z0-9_]/.test(combinedSuffix[0]);

    questions[cand.meta.pairId] = {
      type: 'choice',
      instructions: `Pick the most natural joint Chinese/English phrase for [${cand.meta.pairId}] in this input sentence.`,
      options: cand.options,
      prefix: glueLeft ? fullPrefix : prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: glueRight ? combinedSuffix : suffixHasAsciiHead ? ` ${combinedSuffix}` : combinedSuffix,
      ...(glueLeft ? { glueLeft: true } : {}),
      ...(glueRight ? { glueRight: true } : {}),
      current: cand.meta.currentJoined,
    };
  }

  return {
    payload: {
      model,
      state,
      questions,
      ...(req.clauseId ? { clause_id: req.clauseId } : {}),
    },
    pairMetas: selected.map((s) => s.meta),
  };
}

/**
 * Parse a 2-slot joint scoring `/v1/systemone` response into strictly validated
 * individual `RescorePatch` and `RescoreConfirmation` entries (0% hallucination).
 */
export function parseOpenJevJointPairResponse(
  rawJson: unknown,
  req: RescoreRequest,
  pairMetas: OpenJevJointPairMeta[],
  minConfidence = 0.55
): {
  patches: RescorePatch[];
  confirmations: RescoreConfirmation[];
  slotProbabilities?: Map<string, Record<string, number>>;
} | null {
  if (!rawJson || typeof rawJson !== 'object') return null;

  const obj = rawJson as Record<string, unknown>;
  const answersMap =
    (obj.answers && typeof obj.answers === 'object' ? (obj.answers as Record<string, unknown>) : null) ??
    (obj.results && typeof obj.results === 'object' ? (obj.results as Record<string, unknown>) : null) ??
    obj;

  const metaById = new Map<string, OpenJevJointPairMeta>();
  for (const m of pairMetas) metaById.set(m.pairId, m);

  const patches: RescorePatch[] = [];
  const confirmations: RescoreConfirmation[] = [];
  const slotProbabilities = new Map<string, Record<string, number>>();
  let sawAnyValidAnswer = false;

  for (const [pairId, rawAnswer] of Object.entries(answersMap)) {
    const meta = metaById.get(pairId);
    if (!meta) continue;
    const segA = req.segments[meta.leftIndex];
    const segB = req.segments[meta.rightIndex];
    if (!segA || !segB || segA.userLocked || segB.userLocked) continue;

    let chosen: string | null = null;
    let confidence: number | undefined;
    let currentProb: number | undefined;
    let rawPairProbs: Record<string, number> | undefined;

    if (typeof rawAnswer === 'string') {
      chosen = rawAnswer;
      sawAnyValidAnswer = true;
    } else if (rawAnswer && typeof rawAnswer === 'object') {
      const a = rawAnswer as OpenJevChoiceAnswer;
      const candidate =
        typeof a.answer === 'string'
          ? a.answer
          : typeof a.choice === 'string'
            ? a.choice
            : typeof a.value === 'string'
              ? a.value
              : null;
      if (candidate !== null) {
        chosen = candidate;
        sawAnyValidAnswer = true;
      }
      if (a.probabilities && typeof a.probabilities === 'object') {
        rawPairProbs = a.probabilities;
      }
      if (typeof a.confidence === 'number' && Number.isFinite(a.confidence)) {
        confidence = a.confidence;
      } else if (candidate && a.probabilities && typeof a.probabilities[candidate] === 'number') {
        confidence = a.probabilities[candidate];
      }
      if (a.probabilities && typeof a.probabilities[meta.currentJoined] === 'number') {
        currentProb = a.probabilities[meta.currentJoined];
      }
    }

    if (!chosen) continue;
    const pairTexts = meta.optionMap.get(chosen);
    if (!pairTexts) continue; // 0% hallucination guard
    const [optA, optB] = pairTexts;
    if (!segA.alternatives.includes(optA) || !segB.alternatives.includes(optB)) continue;

    // Marginalize joint 2-slot distribution into per-slot posterior maps for candidate ordering.
    let probsA: Record<string, number> | undefined;
    let probsB: Record<string, number> | undefined;
    if (rawPairProbs) {
      const margA: Record<string, number> = {};
      const margB: Record<string, number> = {};
      let sumA = 0;
      let sumB = 0;
      for (const [joinedOpt, pVal] of Object.entries(rawPairProbs)) {
        if (typeof pVal !== 'number' || !Number.isFinite(pVal) || pVal < 0) continue;
        const pair = meta.optionMap.get(joinedOpt);
        if (!pair) continue;
        if (segA.alternatives.includes(pair[0])) {
          margA[pair[0]] = (margA[pair[0]] ?? 0) + pVal;
          sumA += pVal;
        }
        if (segB.alternatives.includes(pair[1])) {
          margB[pair[1]] = (margB[pair[1]] ?? 0) + pVal;
          sumB += pVal;
        }
      }
      if (sumA > 0) {
        for (const k of Object.keys(margA)) margA[k] = Math.round((margA[k] / sumA) * 10000) / 10000;
        probsA = margA;
      }
      if (sumB > 0) {
        for (const k of Object.keys(margB)) margB[k] = Math.round((margB[k] / sumB) * 10000) / 10000;
        probsB = margB;
      }
    }

    if (optA === segA.text && optB === segB.text) {
      if (probsA) slotProbabilities.set(segA.id, probsA);
      if (probsB) slotProbabilities.set(segB.id, probsB);
      const confVal = Math.round((confidence ?? currentProb ?? minConfidence) * 1000) / 1000;
      confirmations.push({
        segmentId: segA.id,
        text: segA.text,
        confidence: confVal,
        ...(probsA ? { probabilities: probsA } : {}),
      });
      confirmations.push({
        segmentId: segB.id,
        text: segB.text,
        confidence: confVal,
        ...(probsB ? { probabilities: probsB } : {}),
      });
      continue;
    }

    // Protect verified multi-char dictionary phrases against non-dictionary replacements
    const breaksA =
      optA !== segA.text &&
      segA.lang === 'zh' &&
      [...segA.text].length >= 2 &&
      segA.isDictPhrase === true &&
      !(segA.dictPhrases?.includes(optA));
    const breaksB =
      optB !== segB.text &&
      segB.lang === 'zh' &&
      [...segB.text].length >= 2 &&
      segB.isDictPhrase === true &&
      !(segB.dictPhrases?.includes(optB));
    if ((breaksA || breaksB) && (confidence ?? 0) < 0.95) continue;

    if (probsA) slotProbabilities.set(segA.id, probsA);
    if (probsB) slotProbabilities.set(segB.id, probsB);

    const effectiveMin = Math.max(minConfidence, 0.60);
    const strongRelativeWin =
      confidence !== undefined &&
      currentProb !== undefined &&
      currentProb > 0 &&
      confidence >= 0.48 &&
      confidence >= currentProb * 2.2;
    if (confidence !== undefined && confidence < effectiveMin && !strongRelativeWin) continue;

    const roundedConf =
      confidence !== undefined ? Math.round(confidence * 1000) / 1000 : undefined;

    if (optA !== segA.text) {
      patches.push({
        segmentId: segA.id,
        newText: optA,
        reason: 'openjev-joint-pair',
        ...(roundedConf !== undefined ? { confidence: roundedConf } : {}),
        ...(probsA ? { probabilities: probsA } : {}),
      });
    } else if (roundedConf !== undefined) {
      confirmations.push({
        segmentId: segA.id,
        text: segA.text,
        confidence: roundedConf,
        ...(probsA ? { probabilities: probsA } : {}),
      });
    }

    if (optB !== segB.text) {
      patches.push({
        segmentId: segB.id,
        newText: optB,
        reason: 'openjev-joint-pair',
        ...(roundedConf !== undefined ? { confidence: roundedConf } : {}),
        ...(probsB ? { probabilities: probsB } : {}),
      });
    } else if (roundedConf !== undefined) {
      confirmations.push({
        segmentId: segB.id,
        text: segB.text,
        confidence: roundedConf,
        ...(probsB ? { probabilities: probsB } : {}),
      });
    }
  }

  if (!sawAnyValidAnswer && Object.keys(answersMap).length > 0 && !obj.answers && !obj.results) {
    return null;
  }
  return {
    patches,
    confirmations,
    ...(slotProbabilities.size > 0 ? { slotProbabilities } : {}),
  };
}


import { getShuangpinAdapter } from '../core/shuangpin';
import {
  AI_HYSTERESIS_MARGIN,
  AI_HYSTERESIS_MIN_CONFIDENCE,
  CHINESE_PUNCTUATION_MAP,
  ZH_TO_ASCII_PUNCTUATION_MAP,
  countRightNonPunctChars,
  getBilingualHomographForScheme,
  isBilingualHomographRaw,
  isSettledAiSegment,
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

export { isSettledAiSegment };

const MAX_OPENJEV_OPTIONS = 16;
const MAX_OPENJEV_SLOTS = 16;
const MAX_STATE_SUMMARY_LEN = 200;
const MAX_STATE_LEFT_LEN = 180;
const MAX_STATE_CONTEXT_LEN = 360;
const MAX_STATE_HOTWORDS = 24;
const CJK_RE = /[\u4e00-\u9fff]/;
const ASCII_WORD_RE = /^[A-Za-z0-9_.-]+$/;

function formatOpenJevState(req: RescoreRequest, sentenceLine: string): { state: string; left: string } {
  const summary = (req.pageSummary || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, MAX_STATE_SUMMARY_LEN);
  const leftRaw = (req.leftContext || '').replace(/\s+/g, ' ').trim();
  const left =
    leftRaw.length > MAX_STATE_LEFT_LEN
      ? leftRaw.slice(-MAX_STATE_LEFT_LEN).trimStart()
      : leftRaw;
  const ctxRaw = (req.recentContext || '').replace(/\s+/g, ' ').trim();
  const recentCtx =
    ctxRaw.length > MAX_STATE_CONTEXT_LEN
      ? ctxRaw.slice(-MAX_STATE_CONTEXT_LEN).trimStart()
      : ctxRaw;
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
  /** Currently selected text from Layer 1 */
  current?: string;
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
}

export function cleanOptionsForSlot(
  seg: RescoreSegmentInput,
  scheme: InputSchemeId = 'xiaohe'
): string[] {
  const seen = new Set<string>();
  const rawLower = seg.raw.toLowerCase();
  const isHomograph = isBilingualHomographRaw(seg.raw, scheme);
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
    seg.lang === 'en' && rawLower.length > 0 && rawLower === seg.text.toLowerCase();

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

function trailingNonPunctCharCount(trailing?: string): number {
  if (!trailing) return 0;
  const cleaned = trailing.replace(/[^\u4e00-\u9fffA-Za-z0-9]/g, '');
  return [...cleaned].length;
}

export function hasMeaningfulTrailingContext(trailing?: string): boolean {
  if (!trailing) return false;
  return CJK_RE.test(trailing) || trailingNonPunctCharCount(trailing) >= 2;
}

/**
 * Collect candidate slots for OpenJev System One direct-readout.
 * Uses all unlocked uncertain segments with >= 2 clean options; when `broadenToMultiAlt`
 * is true (OpenJev active), also includes unlocked non-punct Chinese/bilingual segments
 * with >= 2 real options (up to MAX_OPENJEV_SLOTS prioritized by ambiguity) so OpenJev
 * can catch confident Layer 1 homophone misses without timing out on long sentences.
 */
export function getOpenJevTargetSlots(
  req: RescoreRequest,
  broadenToMultiAlt = false
): Array<{ seg: RescoreSegmentInput; index: number; options: string[] }> {
  const uncertainIds = new Set(
    getAmbiguousSegments(req, { includeCasingOnlyEn: true }).map((s) => s.id)
  );
  const candidates: Array<{
    seg: RescoreSegmentInput;
    index: number;
    options: string[];
    priority: number;
  }> = [];

  const tailChars = trailingNonPunctCharCount(req.trailingContext);
  const hasTrailingRight = hasMeaningfulTrailingContext(req.trailingContext);

  for (let i = 0; i < req.segments.length; i++) {
    const seg = req.segments[i];
    if (seg.userLocked || seg.lang === 'raw') continue;

    const scheme: InputSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
    const options = cleanOptionsForSlot(seg, scheme);
    if (options.length < 2) continue;

    const hasFollowingContentSeg = req.segments
      .slice(i + 1)
      .some((s) => s.lang !== 'punct' && s.lang !== 'raw' && s.text.trim().length > 0);
    const currentRightChars =
      countRightNonPunctChars(req.segments, i) + (hasFollowingContentSeg ? 0 : tailChars);
    const canRetryPunctWithRight =
      seg.lang === 'punct' &&
      seg.aiResolved === true &&
      seg.aiHadRightContext === false &&
      (hasFollowingContentSeg
        ? countRightNonPunctChars(req.segments, i) > 0
        : hasTrailingRight);
    if (seg.lang === 'punct' && !seg.uncertain && !canRetryPunctWithRight) continue;
    const isHomograph = isBilingualHomographRaw(seg.raw, scheme);
    const settledViaTrailing =
      !hasFollowingContentSeg &&
      tailChars >= 2 &&
      !seg.uncertain &&
      seg.aiPass2Verified === true &&
      (seg.aiConfidence ?? 0) >= 0.85 &&
      seg.aiHadRightContext === true &&
      (!isHomograph ||
        ((seg.aiRightContextLen ?? 0) >= 5 && (seg.aiConfidence ?? 0) >= 0.90)) &&
      (seg.aiRightContextLen ?? tailChars) >= 2 &&
      currentRightChars <= (seg.aiRightContextLen ?? currentRightChars);
    if (
      settledViaTrailing ||
      isSettledAiSegment(seg, i, req.segments.length, req.segments, scheme)
    ) {
      continue;
    }

    const isUncertain = uncertainIds.has(seg.id);
    // In OpenJev mode, also evaluate unlocked Chinese segments that have real homophone choices
    // (avoiding pure-English tokens that are already exact dictionary words unless uncertain/homograph).
    const isBroadCandidate =
      broadenToMultiAlt &&
      (seg.lang === 'zh' || isHomograph) &&
      options.some((o) => CJK_RE.test(o));
    const isRevisableAiWithRightContext =
      Boolean(seg.aiResolved) && (i < req.segments.length - 1 || (!hasFollowingContentSeg && tailChars > 0));

    if (
      isUncertain ||
      isHomograph ||
      isBroadCandidate ||
      isRevisableAiWithRightContext ||
      canRetryPunctWithRight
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
        seg.aiPass2Verified && seg.aiHadRightContext
          ? hasRightGrowth
            ? basePriority + 2
            : basePriority + 4
          : basePriority;
      candidates.push({ seg, index: i, options, priority });
    }
  }

  if (candidates.length > MAX_OPENJEV_SLOTS) {
    candidates.sort((a, b) => a.priority - b.priority || b.index - a.index);
    candidates.length = MAX_OPENJEV_SLOTS;
    candidates.sort((a, b) => a.index - b.index);
  }

  return candidates.map(({ seg, index, options }) => ({ seg, index, options }));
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
    const fullPrefix = left
      ? joinSegmentsNatural([left, clausePrefix])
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

    // Add natural boundary spacing hints around the slot when joining Latin/CJK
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

    questions[seg.id] = {
      type: 'choice',
      instructions: `Pick the most natural Chinese/English option for [${seg.id}] in this input sentence.`,
      options,
      prefix: prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: suffixHasAsciiHead ? ` ${combinedSuffix}` : combinedSuffix,
      current: seg.text,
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
 * Parse an OpenJev / TypeSafe Jev `/v1/systemone` (or `/v1/decisions`) response
 * with strict 0%-hallucination validation and calibrated confidence gating.
 */
export function parseOpenJevResponse(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55,
  outConfirmations?: RescoreConfirmation[]
): RescorePatch[] | null {
  if (!rawJson || typeof rawJson !== 'object') return null;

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
  let sawAnyValidAnswerObj = false;

  for (const [segId, rawAnswer] of Object.entries(answersMap)) {
    const entry = segById.get(segId);
    if (!entry) continue;
    const { seg, index: segIndex } = entry;

    let chosen: string | null = null;
    let confidence: number | undefined;
    let currentProb: number | undefined;

    if (typeof rawAnswer === 'string') {
      chosen = rawAnswer;
      sawAnyValidAnswerObj = true;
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
        sawAnyValidAnswerObj = true;
      }
      if (typeof a.confidence === 'number' && Number.isFinite(a.confidence)) {
        confidence = a.confidence;
      } else if (candidate && a.probabilities && typeof a.probabilities[candidate] === 'number') {
        confidence = a.probabilities[candidate];
      }
      if (a.probabilities && typeof a.probabilities[seg.text] === 'number') {
        currentProb = a.probabilities[seg.text];
      }
    }

    if (!chosen) continue;
    if (seg.userLocked) continue; // NEVER overwrite user-locked words
    if (!seg.alternatives.includes(chosen)) continue; // 0% hallucination guard
    if (chosen === seg.text) {
      if (outConfirmations) {
        const topProb = confidence ?? currentProb ?? minConfidence;
        outConfirmations.push({
          segmentId: segId,
          text: chosen,
          confidence: Math.round(topProb * 1000) / 1000,
        });
      }
      continue;
    }

    const tailChars = trailingNonPunctCharCount(req.trailingContext);
    const hasFollowingContentSeg = req.segments
      .slice(segIndex + 1)
      .some((s) => s.lang !== 'punct' && s.lang !== 'raw' && s.text.trim().length > 0);
    const currentRightChars =
      countRightNonPunctChars(req.segments, segIndex) + (hasFollowingContentSeg ? 0 : tailChars);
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
    if (seg.aiPass2Verified === true && !bypassHomographHysteresis) {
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
      : hasRightContext
        ? minConfidence
        : Math.max(minConfidence, 0.62);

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
    const isZhHomographToEnWithoutRight =
      seg.lang === 'zh' &&
      !hasRightContext &&
      !seg.spaceBefore &&
      isHomograph &&
      /^[\x00-\x7F]+$/.test(chosen);
    if (isZhHomographToEnWithoutRight) {
      if ((confidence ?? 0) < 0.88) continue;
    }

    // Confidence gating: accept if calibrated posterior >= effectiveMinConfidence, OR when choosing
    // among multiple options the winner beats current text by >= 2.5x (>= 0.40 with right context,
    // >= 0.50 without right context).
    const strongRelativeWin =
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
    });
  }

  // If the server returned an unrecognized schema with zero matching question keys, treat as failure
  if (!sawAnyValidAnswerObj && Object.keys(answersMap).length > 0 && !obj.answers && !obj.results) {
    return null;
  }

  return patches;
}

export function parseOpenJevResponseWithConfirmations(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55
): { patches: RescorePatch[]; confirmations: RescoreConfirmation[] } | null {
  const confirmations: RescoreConfirmation[] = [];
  const patches = parseOpenJevResponse(rawJson, req, minConfidence, confirmations);
  if (patches === null) return null;
  return { patches, confirmations };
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
  const { state, left } = formatOpenJevState(req, sentenceWithTrailing);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const sp of validSpans) {
    const leftSegTexts = req.segments.slice(0, sp.startSegIndex).map((s) => s.text);
    const rightSegTexts = req.segments.slice(sp.endSegIndex + 1).map((s) => s.text);
    const clausePrefix = joinSegmentsNatural(leftSegTexts);
    const fullPrefix = left ? joinSegmentsNatural([left, clausePrefix]) : clausePrefix;
    const rawSuffix = joinSegmentsNatural(rightSegTexts);
    const suffix =
      rightSegTexts.length > 0
        ? normTrailing
          ? `${rawSuffix}${normTrailing}`
          : rawSuffix
        : normTrailing.trimStart();

    const prefixHasAsciiTail =
      fullPrefix.length > 0 && ASCII_WORD_RE.test(fullPrefix[fullPrefix.length - 1]);
    const suffixHasAsciiHead = suffix.length > 0 && ASCII_WORD_RE.test(suffix[0]);

    const opts = Array.from(new Set(sp.alternatives.filter(Boolean))).slice(0, MAX_OPENJEV_OPTIONS);
    if (sp.currentText && !opts.includes(sp.currentText)) {
      if (opts.length >= MAX_OPENJEV_OPTIONS) opts[opts.length - 1] = sp.currentText;
      else opts.push(sp.currentText);
    }
    if (opts.length < 2) continue;

    questions[sp.spanId] = {
      type: 'choice',
      instructions: `Pick the most natural Chinese phrase/segmentation for [${sp.spanId}] in this input sentence.`,
      options: opts,
      prefix: prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: suffixHasAsciiHead ? ` ${suffix}` : suffix,
      current: sp.currentText,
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

    if (typeof rawAnswer === 'string') {
      chosen = rawAnswer;
      sawAnyValidAnswerObj = true;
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
        sawAnyValidAnswerObj = true;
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
    if (!sp.alternatives.includes(chosen)) continue; // 0% hallucination guard
    if (chosen === sp.currentText) continue; // No-op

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
          sp.alternativeSegments?.[chosen],
          req.segments.slice(sp.startSegIndex, sp.endSegIndex + 1)
        )
      : { broken: false, allBrokenUncertain: false };
    const breaksDictPhrase = brokenCheck.broken;
    const hasUncertainInsideMultiSegSpan =
      breaksDictPhrase && sp.startSegIndex < sp.endSegIndex && brokenCheck.allBrokenUncertain;
    const effectiveMinConfidence = breaksDictPhrase
      ? hasUncertainInsideMultiSegSpan
        ? Math.max(minConfidence, 0.68)
        : Math.max(minConfidence, 0.80)
      : isSingleVerifiedDictReplacement
        ? Math.max(minConfidence, 0.72)
        : hasRightContext
          ? minConfidence
          : Math.max(minConfidence, 0.62);
    const strongRelativeWin =
      !breaksDictPhrase &&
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
      newSegments: sp.alternativeSegments?.[chosen],
      reason: 'openjev-nbest-lattice',
      ...(confidence !== undefined ? { confidence: Math.round(confidence * 1000) / 1000 } : {}),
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
} | null {
  if (!spanPatches || spanPatches.length === 0) return null;
  const nextSegments: RescoreSegmentInput[] = req.segments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
  }));
  const sorted = [...spanPatches].sort((a, b) => b.startSegIndex - a.startSegIndex);
  let lastTouchedStart = Infinity;
  const appliedSpans: RescoreSpanPatch[] = [];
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
    const usesSemicolon = getShuangpinAdapter(req.settings?.pinyinScheme ?? 'xiaohe').usesSemicolon;
    const items = normalizeSpanPatchItems(rawItems, usesSemicolon);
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
      return {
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
    });

    nextSegments.splice(
      sp.startSegIndex,
      sp.endSegIndex - sp.startSegIndex + 1,
      ...replacementSegs
    );
    lastTouchedStart = sp.startSegIndex;
    appliedSpans.push(sp);
  }

  if (appliedSpans.length === 0) return null;

  for (let i = 0; i < nextSegments.length; i++) {
    nextSegments[i].id = `seg-${i}`;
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
  };
}

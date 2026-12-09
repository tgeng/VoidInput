import { BILINGUAL_HOMOGRAPHS } from '../shared/constants';
import type {
  RescorePatch,
  RescoreRequest,
  RescoreSegmentInput,
  RescoreSpanCandidate,
  RescoreSpanPatch,
} from '../shared/types';
import { getAmbiguousSegments } from './prompt';

const MAX_OPENJEV_OPTIONS = 8;
const MAX_OPENJEV_SLOTS = 10;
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
}

export interface OpenJevChoiceAnswer {
  type?: string;
  answer?: string;
  choice?: string;
  value?: string;
  confidence?: number;
  probabilities?: Record<string, number>;
}

function cleanOptionsForSlot(seg: RescoreSegmentInput): string[] {
  const seen = new Set<string>();
  const rawLower = seg.raw.toLowerCase();
  const isHomograph = Boolean(BILINGUAL_HOMOGRAPHS[rawLower]);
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

function joinSegmentsNatural(parts: string[]): string {
  let out = '';
  for (const tok of parts) {
    if (!tok) continue;
    if (!out) {
      out = tok;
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
  const uncertainIds = new Set(getAmbiguousSegments(req).map((s) => s.id));
  const candidates: Array<{
    seg: RescoreSegmentInput;
    index: number;
    options: string[];
    priority: number;
  }> = [];

  for (let i = 0; i < req.segments.length; i++) {
    const seg = req.segments[i];
    if (seg.userLocked || seg.lang === 'punct' || seg.lang === 'raw') continue;

    const options = cleanOptionsForSlot(seg);
    if (options.length < 2) continue;

    const isUncertain = uncertainIds.has(seg.id);
    const isHomograph = Boolean(BILINGUAL_HOMOGRAPHS[seg.raw.toLowerCase()]);
    // In OpenJev mode, also evaluate unlocked Chinese segments that have real homophone choices
    // (avoiding pure-English tokens that are already exact dictionary words unless uncertain/homograph).
    const isBroadCandidate =
      broadenToMultiAlt &&
      (seg.lang === 'zh' || isHomograph) &&
      options.some((o) => CJK_RE.test(o));

    if (isUncertain || isHomograph || isBroadCandidate) {
      // Priority: 0 = uncertain/homograph, 1 = 2-char zh phrase (often compositional), 2 = single-char zh, 3 = other
      const priority =
        isUncertain || isHomograph
          ? 0
          : seg.raw.length === 4
            ? 1
            : seg.raw.length === 2
              ? 2
              : 3;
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
  const sentenceWithPlaceholders = joinSegmentsNatural(renderedStateParts);
  const { state, left } = formatOpenJevState(req, sentenceWithPlaceholders);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const { seg, index, options } of slots) {
    const leftSegTexts = req.segments.slice(0, index).map((s) => s.text);
    const rightSegTexts = req.segments.slice(index + 1).map((s) => s.text);
    const clausePrefix = joinSegmentsNatural(leftSegTexts);
    const fullPrefix = left
      ? joinSegmentsNatural([left, clausePrefix])
      : clausePrefix;
    const suffix = joinSegmentsNatural(rightSegTexts);

    // Add natural boundary spacing hints around the slot when joining Latin/CJK
    const prefixHasAsciiTail = fullPrefix.length > 0 && ASCII_WORD_RE.test(fullPrefix[fullPrefix.length - 1]);
    const suffixHasAsciiHead = suffix.length > 0 && ASCII_WORD_RE.test(suffix[0]);

    questions[seg.id] = {
      type: 'choice',
      instructions: `Pick the most natural Chinese/English option for [${seg.id}] in this input sentence.`,
      options,
      prefix: prefixHasAsciiTail ? `${fullPrefix} ` : fullPrefix,
      suffix: suffixHasAsciiHead ? ` ${suffix}` : suffix,
      current: seg.text,
    };
  }

  return {
    model,
    state,
    questions,
  };
}

/**
 * Parse an OpenJev / TypeSafe Jev `/v1/systemone` (or `/v1/decisions`) response
 * with strict 0%-hallucination validation and calibrated confidence gating.
 */
export function parseOpenJevResponse(
  rawJson: unknown,
  req: RescoreRequest,
  minConfidence = 0.55
): RescorePatch[] | null {
  if (!rawJson || typeof rawJson !== 'object') return null;

  const obj = rawJson as Record<string, unknown>;
  const answersMap =
    (obj.answers && typeof obj.answers === 'object' ? (obj.answers as Record<string, unknown>) : null) ??
    (obj.results && typeof obj.results === 'object' ? (obj.results as Record<string, unknown>) : null) ??
    obj;

  const segById = new Map<string, RescoreSegmentInput>();
  for (const seg of req.segments) {
    segById.set(seg.id, seg);
  }

  const patches: RescorePatch[] = [];
  let sawAnyValidAnswerObj = false;

  for (const [segId, rawAnswer] of Object.entries(answersMap)) {
    const seg = segById.get(segId);
    if (!seg) continue;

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
    if (chosen === seg.text) continue; // No-op

    // Confidence gating: accept if calibrated posterior >= minConfidence, OR when choosing among
    // 5-8 options and the winner beats Layer 1's current text by >= 2.5x with >= 0.40 posterior.
    const strongRelativeWin =
      confidence !== undefined &&
      currentProb !== undefined &&
      confidence >= Math.min(minConfidence, 0.40) &&
      confidence >= currentProb * 2.5;
    if (confidence !== undefined && confidence < minConfidence && !strongRelativeWin) {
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
  const { state, left } = formatOpenJevState(req, sentenceFull);

  const questions: Record<string, OpenJevChoiceQuestion> = {};
  for (const sp of validSpans) {
    const leftSegTexts = req.segments.slice(0, sp.startSegIndex).map((s) => s.text);
    const rightSegTexts = req.segments.slice(sp.endSegIndex + 1).map((s) => s.text);
    const clausePrefix = joinSegmentsNatural(leftSegTexts);
    const fullPrefix = left ? joinSegmentsNatural([left, clausePrefix]) : clausePrefix;
    const suffix = joinSegmentsNatural(rightSegTexts);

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
  };
}

/**
 * Parse Pass-1 OpenJev N-Best span responses with strict 0%-hallucination validation,
 * userLocked protection, and calibrated confidence / relative-lead gating.
 */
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

    const strongRelativeWin =
      confidence !== undefined &&
      currentProb !== undefined &&
      confidence >= Math.min(minConfidence, 0.40) &&
      confidence >= currentProb * 2.5;
    if (confidence !== undefined && confidence < minConfidence && !strongRelativeWin) {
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

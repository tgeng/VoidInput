import { isCasingOnlyEnSegment } from '../shared/constants';
import type {
  RescorePatch,
  RescoreRequest,
  RescoreSegmentInput,
  ShuangpinSchemeId,
} from '../shared/types';

const MAX_PROMPT_SUMMARY_LEN = 220;
const MAX_PROMPT_LEFT_LEN = 140;
const MAX_PROMPT_CONTEXT_LEN = 320;
const MAX_PROMPT_ALTS = 6;

function uniqueAlternatives(seg: RescoreSegmentInput): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const alt of seg.alternatives) {
    if (alt && !seen.has(alt)) {
      seen.add(alt);
      out.push(alt);
    }
  }
  return out;
}

/** Return unlocked uncertain segments that have >1 legal alternative (excluding casing-only EN unless requested). */
export function getAmbiguousSegments(
  req: RescoreRequest,
  opts?: { includeCasingOnlyEn?: boolean }
): RescoreSegmentInput[] {
  const includeCasingOnlyEn = opts?.includeCasingOnlyEn ?? false;
  const scheme: ShuangpinSchemeId = req.settings?.pinyinScheme ?? 'xiaohe';
  return req.segments.filter(
    (seg) =>
      !seg.userLocked &&
      seg.uncertain &&
      uniqueAlternatives(seg).length > 1 &&
      (includeCasingOnlyEn || !isCasingOnlyEnSegment(seg, scheme))
  );
}

export function hasAmbiguousSegments(req: RescoreRequest): boolean {
  return getAmbiguousSegments(req).length > 0;
}

function formatSentenceWithSlots(
  segments: RescoreSegmentInput[],
  scheme: ShuangpinSchemeId = 'xiaohe'
): string {
  const parts: string[] = [];
  for (const seg of segments) {
    const alts = uniqueAlternatives(seg);
    if (!seg.userLocked && seg.uncertain && alts.length > 1 && !isCasingOnlyEnSegment(seg, scheme)) {
      const shown = alts.slice(0, MAX_PROMPT_ALTS);
      // Ensure the segment's current text is visible if it exists in legal alternatives
      if (seg.text && alts.includes(seg.text) && !shown.includes(seg.text)) {
        shown[shown.length - 1] = seg.text;
      }
      parts.push(`[${seg.id}: ${shown.join(' | ')}]`);
    } else if (seg.text) {
      parts.push(seg.text);
    }
  }
  return parts.join(' ').replace(/\s+/g, ' ').trim();
}

/**
 * Build an ultra-compact lattice-rescoring prompt for small local SLMs
 * (Gemini Nano / Qwen-0.5B / Ollama). Only unlocked uncertain segments are
 * rendered as `[id: cand1 | cand2 | ...]` slots.
 */
export function buildRescorePrompt(req: RescoreRequest): string {
  const summary = (req.pageSummary || '')
    .replace(/\s+/g, ' ')
    .trim()
    .slice(0, MAX_PROMPT_SUMMARY_LEN);

  const leftRaw = (req.leftContext || '').replace(/\s+/g, ' ').trim();
  const left =
    leftRaw.length > MAX_PROMPT_LEFT_LEN
      ? leftRaw.slice(-MAX_PROMPT_LEFT_LEN).trimStart()
      : leftRaw;

  const ctxRaw = (req.recentContext || '').replace(/\s+/g, ' ').trim();
  const recentCtx =
    ctxRaw.length > MAX_PROMPT_CONTEXT_LEN
      ? ctxRaw.slice(-MAX_PROMPT_CONTEXT_LEN).trimStart()
      : ctxRaw;

  const keywords = Array.isArray(req.hotwords)
    ? Array.from(new Set(req.hotwords.map((w) => w.trim()).filter(Boolean)))
        .slice(0, 20)
        .join(', ')
    : '';

  const sentence = formatSentenceWithSlots(
    req.segments,
    req.settings?.pinyinScheme ?? 'xiaohe'
  );

  return [
    'Pick the best option for each [id: opt1 | opt2] slot in this mixed Chinese-English input.',
    'Use only exact options inside each slot. Return JSON only: {"patches":[{"segmentId":"id","newText":"option"}]}.',
    `Page(${req.domainKind}): ${summary || '(none)'}`,
    ...(keywords ? [`Keywords: ${keywords}`] : []),
    ...(recentCtx ? [`Context: ${recentCtx}`] : []),
    `Left: ${left || '(start)'}`,
    `Text: ${sentence}`,
  ].join('\n');
}

export function extractJsonFromModelOutput(raw: string): unknown | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;

  // 1. Direct parse
  try {
    return JSON.parse(trimmed);
  } catch {
    // continue
  }

  // 2. Markdown code fence extraction (```json ... ``` or ``` ... ```)
  const fenceMatches = trimmed.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi);
  for (const match of fenceMatches) {
    const inner = match[1]?.trim();
    if (!inner) continue;
    try {
      return JSON.parse(inner);
    } catch {
      // try next fence
    }
  }

  // 3. Extract outermost JSON object or array substring from noisy prose
  const firstBrace = trimmed.indexOf('{');
  const lastBrace = trimmed.lastIndexOf('}');
  if (firstBrace >= 0 && lastBrace > firstBrace) {
    try {
      return JSON.parse(trimmed.slice(firstBrace, lastBrace + 1));
    } catch {
      // fall through
    }
  }

  const firstBracket = trimmed.indexOf('[');
  const lastBracket = trimmed.lastIndexOf(']');
  if (firstBracket >= 0 && lastBracket > firstBracket) {
    try {
      return JSON.parse(trimmed.slice(firstBracket, lastBracket + 1));
    } catch {
      // fall through
    }
  }

  return undefined;
}

interface RawPatchLike {
  segmentId?: unknown;
  id?: unknown;
  newText?: unknown;
  text?: unknown;
  choice?: unknown;
  value?: unknown;
  reason?: unknown;
}

/**
 * Parse raw SLM output (including markdown code fences) and STRICTLY validate
 * every patch against `req.segments`:
 * - segmentId must exist
 * - segment.userLocked must be false
 * - newText must be an exact member of segment.alternatives
 * Guarantees 0% hallucination.
 */
export function parseAndValidatePatches(
  rawModelOutput: string,
  req: RescoreRequest
): RescorePatch[] {
  if (typeof rawModelOutput !== 'string' || !rawModelOutput.trim()) {
    return [];
  }

  const parsed = extractJsonFromModelOutput(rawModelOutput);
  if (parsed === undefined || parsed === null) {
    return [];
  }

  const segById = new Map<string, RescoreSegmentInput>();
  for (const seg of req.segments) {
    segById.set(seg.id, seg);
  }

  let rawItems: RawPatchLike[] = [];
  if (Array.isArray(parsed)) {
    rawItems = parsed as RawPatchLike[];
  } else if (typeof parsed === 'object') {
    const obj = parsed as Record<string, unknown>;
    if (Array.isArray(obj.patches)) {
      rawItems = obj.patches as RawPatchLike[];
    } else if (Array.isArray(obj.replacements)) {
      rawItems = obj.replacements as RawPatchLike[];
    } else {
      // Tolerate flat `{ [segmentId]: newText }` map if keys match segment IDs
      rawItems = Object.entries(obj)
        .filter(([, val]) => typeof val === 'string')
        .map(([k, v]) => ({ segmentId: k, newText: v }));
    }
  }

  const patches: RescorePatch[] = [];
  const seenIds = new Set<string>();

  for (const item of rawItems) {
    if (!item || typeof item !== 'object') continue;
    const segmentId =
      typeof item.segmentId === 'string'
        ? item.segmentId
        : typeof item.id === 'string'
          ? item.id
          : null;
    if (!segmentId || seenIds.has(segmentId)) continue;

    const seg = segById.get(segmentId);
    if (!seg) continue; // Reject hallucinated segmentId
    if (seg.userLocked) continue; // Never touch user-locked segments

    const newText =
      typeof item.newText === 'string'
        ? item.newText
        : typeof item.text === 'string'
          ? item.text
          : typeof item.choice === 'string'
            ? item.choice
            : typeof item.value === 'string'
              ? item.value
              : null;

    if (newText === null) continue;
    if (!seg.alternatives.includes(newText)) continue; // Reject hallucinated candidate
    if (newText === seg.text) continue; // No-op

    seenIds.add(segmentId);
    const patch: RescorePatch = { segmentId, newText };
    if (typeof item.reason === 'string' && item.reason.trim()) {
      patch.reason = item.reason.trim().slice(0, 80);
    }
    patches.push(patch);
  }

  return patches;
}

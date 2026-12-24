import type { ClauseToken, JointDecoder } from './decoder';
import type { CorrectionLogEntry, DecodedSegment } from '../shared/types';

export type CorrectionBucket =
  | 'openjev_overrode_layer1'
  | 'layer1_wrong_candidate_missing'
  | 'layer1_wrong_ranking';

export interface AnalyzedEdit {
  correctionId: string;
  raw: string;
  from: string;
  to: string;
  bucket: CorrectionBucket;
  layer1TextAtSpan: string;
  initialText: string;
  finalText: string;
}

export interface CorrectionAnalysisReport {
  totalRawEntries: number;
  deduplicatedEntries: number;
  totalEdits: number;
  buckets: Record<CorrectionBucket, number>;
  topPatterns: Array<{ key: string; count: number; bucket: CorrectionBucket }>;
  edits: AnalyzedEdit[];
}

export function deduplicateCorrections(
  entries: CorrectionLogEntry[]
): CorrectionLogEntry[] {
  const byId = new Map<string, CorrectionLogEntry>();
  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    if (!entry || typeof entry !== 'object') continue;
    const key = entry.correctionId || `idx_${i}`;
    const prev = byId.get(key);
    if (!prev || entry.ts >= prev.ts) {
      byId.set(key, entry);
    }
  }
  return Array.from(byId.values());
}

/**
 * Rebuild clause tokens matching `controller.ts:rebuildTokensFromSegments`:
 * merge contiguous non-`spaceBefore` word segments into one `{ kind: 'word' }` token
 * and emit `{ kind: 'space', raw: ' ' }` wherever `seg.spaceBefore` is true after index 0.
 */
export function correctionSegmentsToTokens(entry: CorrectionLogEntry): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  let wordBuf = '';
  const flushWord = () => {
    if (wordBuf) {
      tokens.push({ kind: 'word', raw: wordBuf });
      wordBuf = '';
    }
  };

  for (let i = 0; i < entry.initialSegments.length; i++) {
    const seg = entry.initialSegments[i];
    if (!seg.raw) continue;
    if (i > 0 && seg.spaceBefore) {
      flushWord();
      tokens.push({ kind: 'space', raw: ' ' });
    }
    if (seg.lang === 'punct') {
      flushWord();
      tokens.push({ kind: 'punct', raw: seg.raw });
    } else if (/^\s+$/.test(seg.raw)) {
      flushWord();
      tokens.push({ kind: 'space', raw: ' ' });
    } else {
      wordBuf += seg.raw;
    }
  }
  flushWord();
  return tokens;
}

function findSpanTextAndAlternatives(
  segments: DecodedSegment[],
  rawNeedle: string,
  expectedFrom: string
): { text: string; alternatives: Set<string> } {
  const exact = segments.find((s) => s.raw === rawNeedle && s.text === expectedFrom);
  if (exact) {
    return { text: exact.text, alternatives: new Set(exact.alternatives) };
  }
  const byRaw = segments.find((s) => s.raw === rawNeedle);
  if (byRaw) {
    return { text: byRaw.text, alternatives: new Set(byRaw.alternatives) };
  }
  for (let i = 0; i < segments.length; i++) {
    let rawAcc = '';
    let textAcc = '';
    for (let j = i; j < segments.length; j++) {
      rawAcc += segments[j].raw;
      textAcc += segments[j].text;
      if (rawAcc === rawNeedle) {
        return { text: textAcc, alternatives: new Set([textAcc]) };
      }
      if (rawAcc.length >= rawNeedle.length) break;
    }
  }
  return { text: '', alternatives: new Set() };
}

function didOpenJevTouchSpan(
  entry: CorrectionLogEntry,
  rawNeedle: string,
  expectedFrom: string
): boolean {
  const segRanges: Array<{
    start: number;
    end: number;
    raw: string;
    text: string;
    aiTouched: boolean;
  }> = [];
  let cursor = 0;
  for (let i = 0; i < entry.initialSegments.length; i++) {
    const seg = entry.initialSegments[i];
    if (i > 0 && seg.spaceBefore) {
      cursor += 1;
    }
    const start = cursor;
    const end = cursor + seg.raw.length;
    cursor = end;
    const overlapsOverride = entry.aiOverrides.some(
      (ov) => ov.rawEnd > start && ov.rawStart < end
    );
    segRanges.push({
      start,
      end,
      raw: seg.raw,
      text: seg.text,
      aiTouched: Boolean(seg.aiResolved || seg.aiPass2Verified || overlapsOverride),
    });
  }

  // Exact match on a single segment
  for (const sr of segRanges) {
    if (sr.raw === rawNeedle && sr.text === expectedFrom) {
      return sr.aiTouched;
    }
  }
  // Sub-segment match (e.g. 1-char edit inside a multi-char AI-touched segment)
  if (rawNeedle && expectedFrom) {
    for (const sr of segRanges) {
      if (sr.raw.includes(rawNeedle) && sr.text.includes(expectedFrom) && sr.aiTouched) {
        return true;
      }
    }
  }
  // Multi-segment contiguous slice match
  for (let i = 0; i < segRanges.length; i++) {
    let rawAcc = '';
    let textAcc = '';
    let anyAi = false;
    for (let j = i; j < segRanges.length; j++) {
      rawAcc += segRanges[j].raw;
      textAcc += segRanges[j].text;
      anyAi = anyAi || segRanges[j].aiTouched;
      if (rawAcc === rawNeedle && textAcc === expectedFrom) {
        return anyAi;
      }
      if (rawAcc.length >= rawNeedle.length) break;
    }
  }
  return false;
}

function hasLexiconCharCandidate(
  decoder: JointDecoder,
  raw: string,
  targetChar: string
): boolean {
  const lower = raw.toLowerCase();
  if (lower.length !== 2) return false;
  const lexicon = decoder.getLexiconData();
  const canonical =
    decoder.getPinyinScheme() === 'xiaohe'
      ? lower
      : decoder.getShuangpinAdapter().toCanonicalPair?.(lower) ?? lower;
  return (lexicon.chars[canonical] ?? []).some(([ch]) => ch === targetChar);
}

export function analyzeCorrections(
  rawEntries: CorrectionLogEntry[],
  decoder: JointDecoder
): CorrectionAnalysisReport {
  const deduped = deduplicateCorrections(rawEntries);
  const buckets: Record<CorrectionBucket, number> = {
    openjev_overrode_layer1: 0,
    layer1_wrong_candidate_missing: 0,
    layer1_wrong_ranking: 0,
  };
  const patternCounts = new Map<
    string,
    { count: number; bucket: CorrectionBucket }
  >();
  const analyzedEdits: AnalyzedEdit[] = [];

  for (const entry of deduped) {
    const tokens = correctionSegmentsToTokens(entry);
    if (tokens.length === 0) continue;
    const prevScheme = decoder.getPinyinScheme();
    if (entry.scheme && entry.scheme !== prevScheme) {
      decoder.setPinyinScheme(entry.scheme);
    }
    try {
      const decoded = decoder.decodeClause(tokens, {
        leftContext: entry.leftContext || undefined,
      });

      for (const edit of entry.edits) {
        if (!edit.raw || !edit.to || edit.from === edit.to) continue;
        const span = findSpanTextAndAlternatives(decoded, edit.raw, edit.from);
        const aiTouched = didOpenJevTouchSpan(entry, edit.raw, edit.from);
        let bucket: CorrectionBucket;
        if (aiTouched && span.text !== edit.from) {
          bucket = 'openjev_overrode_layer1';
        } else if (
          span.alternatives.has(edit.to) ||
          hasLexiconCharCandidate(decoder, edit.raw, edit.to)
        ) {
          bucket = 'layer1_wrong_ranking';
        } else {
          bucket = 'layer1_wrong_candidate_missing';
        }
        buckets[bucket]++;
        const pKey = `${edit.raw}: ${edit.from || '(empty)'} -> ${edit.to}`;
        const existing = patternCounts.get(pKey);
        if (existing) {
          existing.count++;
        } else {
          patternCounts.set(pKey, { count: 1, bucket });
        }
        analyzedEdits.push({
          correctionId: entry.correctionId,
          raw: edit.raw,
          from: edit.from,
          to: edit.to,
          bucket,
          layer1TextAtSpan: span.text,
          initialText: entry.initialText,
          finalText: entry.finalText,
        });
      }
    } finally {
      if (entry.scheme && entry.scheme !== prevScheme) {
        decoder.setPinyinScheme(prevScheme);
      }
    }
  }

  const topPatterns = Array.from(patternCounts.entries())
    .map(([key, info]) => ({ key, count: info.count, bucket: info.bucket }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 15);

  return {
    totalRawEntries: rawEntries.length,
    deduplicatedEntries: deduped.length,
    totalEdits: analyzedEdits.length,
    buckets,
    topPatterns,
    edits: analyzedEdits,
  };
}

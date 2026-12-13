import {
  JointDecoder,
  type ClauseToken,
  type DecodeOptions,
} from './decoder';
import { scoreChineseBigram, scoreChineseBos } from './bigram';
import type { ShuangpinAdapter } from './shuangpin';
import type { DecodedSegment, LexiconData } from '../shared/types';

export interface TouchKeyCandidate {
  key: string;
  /** Natural log probability (<= 0; nearest key is typically near 0, neighbors negative) */
  logProb: number;
}

/** Ranked spatial key candidates for a single touch tap (descending by logProb) */
export type TouchKeyDistribution = TouchKeyCandidate[];

interface SpatialHypothesis {
  raw: string;
  spatialLogProb: number;
  priorBonus: number;
  lastText?: string;
}

const MAX_CANDIDATES_PER_TAP = 4;
const MAX_PAIR_SPATIAL_DROP = -4.5;
const MAX_CHINESE_BEAM = 20;
const MAX_EVAL_HYPOTHESES = 10;
const SPATIAL_LAMBDA = 3.2;

function normalizeDist(dist: TouchKeyDistribution | undefined, fallbackChar: string): TouchKeyDistribution {
  if (!dist || dist.length === 0) {
    return [{ key: fallbackChar, logProb: 0 }];
  }
  const topLog = dist[0].logProb;
  return dist.slice(0, MAX_CANDIDATES_PER_TAP).map((c) => ({
    key: c.key,
    // Normalize relative to top-1 tap so logProb <= 0 cleanly
    logProb: Math.min(0, c.logProb - topLog),
  }));
}

/**
 * Generate plausible Shuangpin Chinese raw keystroke hypotheses from a sequence of
 * probabilistic touch distributions using syllable legality pruning + dictionary phrase
 * & statistical bigram/BOS bonuses.
 */
function generateChineseSpatialHypotheses(
  dists: TouchKeyDistribution[],
  lexicon: LexiconData,
  adapter: ShuangpinAdapter
): SpatialHypothesis[] {
  const len = dists.length;
  if (len < 2 || len % 2 !== 0) {
    return [];
  }

  // For long touchscreen Shuangpin runs (>16 keys = >8 Chinese chars), keep the exact top-1 prefix
  // and run spatial beam search over a bounded 16-key window around the first illegal pair (or the
  // trailing 12 keys) so long sentences still recover from single spatial mis-taps without lag!
  if (len > 16) {
    const top1Str = dists.map((d) => (d[0]?.key ?? '').toLowerCase()).join('');
    let firstIllegalPos = -1;
    for (let i = 0; i < len; i += 2) {
      if (!adapter.isValidPair(top1Str.slice(i, i + 2))) {
        firstIllegalPos = i;
        break;
      }
    }
    const windowStart =
      firstIllegalPos >= 0
        ? Math.max(0, Math.min(len - 16, firstIllegalPos - 4))
        : len - 12;
    const windowEnd = Math.min(len, windowStart + 16);
    const prefixRaw = top1Str.slice(0, windowStart);
    const suffixRaw = top1Str.slice(windowEnd);
    const subHyps = generateChineseSpatialHypotheses(
      dists.slice(windowStart, windowEnd),
      lexicon,
      adapter
    );
    return subHyps.map((h) => ({
      raw: prefixRaw + h.raw + suffixRaw,
      spatialLogProb: h.spatialLogProb,
      priorBonus: h.priorBonus,
    }));
  }

  let beam: SpatialHypothesis[] = [{ raw: '', spatialLogProb: 0, priorBonus: 0, lastText: '' }];

  for (let pos = 0; pos < len; pos += 2) {
    const d1 = dists[pos];
    const d2 = dists[pos + 1];
    const validPairs: Array<{ syl: string; lp: number; charFreq: number; topChar: string }> = [];

    for (const c1 of d1) {
      const k1 = c1.key.toLowerCase();
      if (!adapter.isValidCodeChar(k1)) continue;
      for (const c2 of d2) {
        const k2 = c2.key.toLowerCase();
        if (!adapter.isValidCodeChar(k2)) continue;
        const lp = c1.logProb + c2.logProb;
        if (lp < MAX_PAIR_SPATIAL_DROP) continue;
        const syl = k1 + k2;
        if (!adapter.isValidPair(syl)) continue;
        const canon = adapter.toCanonicalPair(syl) ?? syl;
        const topEntry = lexicon.chars[canon]?.[0];
        const topCharFreq = topEntry?.[1] ?? 1.0;
        const topChar = topEntry?.[0] ?? '';
        validPairs.push({ syl, lp, charFreq: topCharFreq, topChar });
      }
    }

    if (validPairs.length === 0) {
      return [];
    }

    // Keep top 7 syllable expansions per slot
    validPairs.sort((a, b) => b.lp * SPATIAL_LAMBDA + b.charFreq * 0.45 - (a.lp * SPATIAL_LAMBDA + a.charFreq * 0.45));
    const prunedPairs = validPairs.slice(0, 7);

    const nextBeam: SpatialHypothesis[] = [];
    for (const state of beam) {
      for (const pair of prunedPairs) {
        const nextRaw = state.raw + pair.syl;
        const nextLp = state.spatialLogProb + pair.lp;
        let bonus = state.priorBonus + pair.charFreq * 0.35;
        let nextLastText = pair.topChar;

        if (pos === 0 && pair.topChar) {
          bonus += scoreChineseBos(pair.topChar) * 0.6;
        } else if (state.lastText && pair.topChar) {
          bonus += scoreChineseBigram(state.lastText, pair.topChar) * 0.65;
        }

        // Reward matching multi-syllable dictionary phrases ending at `nextRaw`
        for (const phraseLen of [4, 6, 8]) {
          if (nextRaw.length >= phraseLen) {
            const tail = nextRaw.slice(-phraseLen);
            const canonTail = adapter.toCanonicalSequence(tail) ?? tail;
            const entries = lexicon.phrases[canonTail];
            if (entries && entries.length > 0) {
              bonus += 4.5 + entries[0][1] * 0.45;
              nextLastText = entries[0][0];
            }
          }
        }

        nextBeam.push({
          raw: nextRaw,
          spatialLogProb: nextLp,
          priorBonus: bonus,
          lastText: nextLastText,
        });
      }
    }

    nextBeam.sort(
      (a, b) =>
        b.spatialLogProb * SPATIAL_LAMBDA + b.priorBonus -
        (a.spatialLogProb * SPATIAL_LAMBDA + a.priorBonus)
    );
    beam = nextBeam.slice(0, MAX_CHINESE_BEAM);
  }

  return beam;
}

/**
 * Generate plausible English word hypotheses by substituting 1 or 2 uncertain touch
 * positions with high-probability spatial neighbor keys and probing the English lexicon.
 */
function generateEnglishSpatialHypotheses(
  dists: TouchKeyDistribution[],
  lexicon: LexiconData
): SpatialHypothesis[] {
  const len = dists.length;
  if (len < 2 || len > 16) return [];

  const nearestChars = dists.map((d) => d[0].key);
  const nearestRaw = nearestChars.join('');
  const nearestLower = nearestRaw.toLowerCase();
  const isInitCap = nearestRaw[0] >= 'A' && nearestRaw[0] <= 'Z';

  const applyCase = (word: string): string => {
    if (!isInitCap || word.length === 0) return word;
    return word[0].toUpperCase() + word.slice(1);
  };

  const results = new Map<string, SpatialHypothesis>();

  const considerWord = (candidateLower: string, spatialLp: number) => {
    const entry = lexicon.english[candidateLower];
    if (!entry) return;
    const rawWithCase = applyCase(candidateLower);
    const existing = results.get(candidateLower);
    const priorBonus = entry[1] * 1.15;
    if (!existing || spatialLp > existing.spatialLogProb) {
      results.set(candidateLower, {
        raw: rawWithCase,
        spatialLogProb: spatialLp,
        priorBonus,
      });
    }
  };

  // Exact match
  considerWord(nearestLower, 0);

  // Collect positions with plausible alternate keys (wider radius -3.4 for touchscreen English slips)
  const altPositions: Array<{ idx: number; alts: TouchKeyCandidate[] }> = [];
  for (let i = 0; i < len; i++) {
    const alts = dists[i]
      .slice(1)
      .filter((c) => c.logProb >= -3.4 && /^[a-zA-Z]$/.test(c.key));
    if (alts.length > 0) {
      altPositions.push({ idx: i, alts });
    }
  }

  // 1-position spatial substitutions
  for (const pos of altPositions) {
    for (const alt of pos.alts) {
      const cand =
        nearestLower.slice(0, pos.idx) +
        alt.key.toLowerCase() +
        nearestLower.slice(pos.idx + 1);
      considerWord(cand, alt.logProb);
    }
  }

  // 2-position spatial substitutions (top 6 most ambiguous positions)
  const topAmbiguous = [...altPositions]
    .sort((a, b) => b.alts[0].logProb - a.alts[0].logProb)
    .slice(0, 6);
  for (let i = 0; i < topAmbiguous.length; i++) {
    for (let j = i + 1; j < topAmbiguous.length; j++) {
      const p1 = topAmbiguous[i];
      const p2 = topAmbiguous[j];
      const first = p1.idx < p2.idx ? p1 : p2;
      const second = p1.idx < p2.idx ? p2 : p1;
      for (const a1 of first.alts.slice(0, 2)) {
        for (const a2 of second.alts.slice(0, 2)) {
          const lp = a1.logProb + a2.logProb;
          if (lp < -4.6) continue;
          const cand =
            nearestLower.slice(0, first.idx) +
            a1.key.toLowerCase() +
            nearestLower.slice(first.idx + 1, second.idx) +
            a2.key.toLowerCase() +
            nearestLower.slice(second.idx + 1);
          considerWord(cand, lp);
        }
      }
    }
  }

  return Array.from(results.values()).sort(
    (a, b) =>
      b.spatialLogProb * 2.4 + b.priorBonus -
      (a.spatialLogProb * 2.4 + a.priorBonus)
  );
}

/**
 * Score a decoded segment array for Bayesian spatial-LM reranking.
 * Rewards valid dictionary phrases, fluent Chinese/English words, statistical Chinese
 * inter-segment bigrams & BOS priors, and penalizes raw/OOV splits.
 */
function scoreDecodedSegments(
  segments: DecodedSegment[],
  lexicon: LexiconData,
  adapter: ShuangpinAdapter
): number {
  let score = 0;
  let prevZhText = '';
  let sawAnyContent = false;
  for (const seg of segments) {
    if (seg.lang === 'punct') {
      prevZhText = '';
      continue;
    }
    if (seg.lang === 'raw') {
      score -= 10.0 + seg.raw.length * 1.5;
      prevZhText = '';
      sawAnyContent = true;
      continue;
    }
    if (seg.lang === 'en') {
      const entry = lexicon.english[seg.text.toLowerCase()] ?? lexicon.english[seg.raw.toLowerCase()];
      if (entry) {
        // Scale valid dictionary English words proportionally to keystroke coverage so long exact
        // words (e.g. "disassembly", 11 chars) never lose to fragmented 1-char Chinese + short EN!
        const lenBonus = Math.min(seg.raw.length, 14) * 2.75;
        score += 2.0 + lenBonus + entry[1] * 1.15 + seg.confidence * 2.0;
      } else {
        score += seg.raw.length <= 4 ? 1.0 : -4.0 - (seg.raw.length - 4) * 1.2;
      }
      prevZhText = '';
      sawAnyContent = true;
      continue;
    }
    // Chinese segment
    const charLen = [...seg.text].length;
    const rawLower = (seg.isOneDrop && seg.canonicalRaw ? seg.canonicalRaw : seg.raw).toLowerCase();
    const canonRaw =
      charLen >= 2
        ? (adapter.toCanonicalSequence(rawLower) ?? rawLower)
        : (adapter.toCanonicalPair(rawLower) ?? rawLower);
    if (charLen >= 2) {
      const phraseList = lexicon.phrases[canonRaw];
      const matched = phraseList?.find(([p]) => p === seg.text);
      const freq = matched ? matched[1] : 4.5;
      // Multi-char phrases strongly dominate broken 1-char / 1+2 coincidences (e.g. 输入法 vs 术+突发)
      const longPhraseBonus = charLen >= 3 ? (charLen - 2) * 5.0 : 0;
      score += 7.5 * charLen + longPhraseBonus + freq * 1.1 + seg.confidence * 2.5;
    } else {
      const charList = lexicon.chars[canonRaw];
      const matched = charList?.find(([c]) => c === seg.text);
      const freq = matched ? matched[1] : 1.0;
      score += 2.2 + freq * 0.75 + seg.confidence * 1.5;
    }
    if (prevZhText) {
      const bg = scoreChineseBigram(prevZhText, seg.text);
      score += bg * 1.4;
      // Penalize unrelated 1-char Chinese salad (e.g. "地+萨+颂+恶") that lacks any phrase or bigram cohesion
      if (charLen === 1 && [...prevZhText].length === 1 && bg <= 0.1) {
        score -= 3.2;
      }
    } else if (!sawAnyContent) {
      score += scoreChineseBos(seg.text);
    }
    prevZhText = seg.text;
    sawAnyContent = true;
  }
  // Reward cohesive whole-word decodings over fragmented multi-segment splits
  const contentSegCount = segments.filter((s) => s.lang !== 'punct').length;
  if (contentSegCount > 1) {
    score -= (contentSegCount - 1) * 1.8;
  }
  return score;
}

export interface SpatialDecodeResult {
  segments: DecodedSegment[];
  /** Effective raw string chosen for the final word token (may differ from literal nearest key!) */
  resolvedLastRaw?: string;
}

/**
 * Bayesian Spatial × Language Model joint decoder for touchscreen input.
 *
 * When the active trailing word token carries per-tap 2D Gaussian key distributions (`touchStream`),
 * generates plausible cross-key Xiaohe & English hypotheses, evaluates them with `JointDecoder`,
 * selects the joint MAP winner, and merges close spatial competitors into `segment.alternatives`
 * so BOTH the Honeycomb Radial Picker and Layer 2 OpenJev can leverage spatial uncertainty!
 */
export function decodeClauseWithSpatialModel(
  decoder: JointDecoder,
  lexicon: LexiconData,
  tokens: ClauseToken[],
  lastWordTouchStream: TouchKeyDistribution[] | null | undefined,
  options: DecodeOptions = {}
): SpatialDecodeResult {
  const effectiveOptions: DecodeOptions = {
    ...options,
    touchMode: options.touchMode ?? true,
  };
  const adapter = decoder.getShuangpinAdapter();
  const baseSegments = decoder.decodeClause(tokens, effectiveOptions);
  if (!lastWordTouchStream || lastWordTouchStream.length === 0 || tokens.length === 0) {
    return { segments: baseSegments };
  }

  // Locate the trailing word token to apply spatial joint decoding
  let lastWordIdx = -1;
  for (let i = tokens.length - 1; i >= 0; i--) {
    if (tokens[i].kind === 'word') {
      lastWordIdx = i;
      break;
    }
  }
  if (lastWordIdx === -1) {
    return { segments: baseSegments };
  }

  const targetTok = tokens[lastWordIdx];
  if (targetTok.raw.length !== lastWordTouchStream.length) {
    return { segments: baseSegments };
  }

  // Skip spatial expansion if every tap is unambiguously centered (no 2nd candidate >= -3.4)
  const normDists = lastWordTouchStream.map((d, idx) =>
    normalizeDist(d, targetTok.raw[idx] ?? '')
  );
  const hasAnyAmbiguity = normDists.some(
    (d) => d.length > 1 && d[1].logProb >= -3.4
  );
  if (!hasAnyAmbiguity) {
    return { segments: baseSegments };
  }

  const candidateMap = new Map<string, SpatialHypothesis>();
  candidateMap.set(targetTok.raw, {
    raw: targetTok.raw,
    spatialLogProb: 0,
    priorBonus: 0,
  });

  // 1. Whole-token Chinese Shuangpin spatial beam
  for (const h of generateChineseSpatialHypotheses(normDists, lexicon, adapter).slice(0, 5)) {
    if (!candidateMap.has(h.raw) || h.spatialLogProb > candidateMap.get(h.raw)!.spatialLogProb) {
      candidateMap.set(h.raw, h);
    }
  }

  // 2. Whole-token English spatial search
  for (const h of generateEnglishSpatialHypotheses(normDists, lexicon).slice(0, 5)) {
    if (!candidateMap.has(h.raw) || h.spatialLogProb > candidateMap.get(h.raw)!.spatialLogProb) {
      candidateMap.set(h.raw, h);
    }
  }

  // 3. Mixed Chinese-prefix + English-suffix spatial split (e.g. "womdysreavt" -> "我们用 React")
  // Skip when the exact nearest-key token itself is already an in-lexicon English word (>= 5 chars)
  const isExactLongEnWord =
    targetTok.raw.length >= 5 && lexicon.english[targetTok.raw.toLowerCase()] !== undefined;
  if (normDists.length >= 6 && !isExactLongEnWord) {
    for (let split = 2; split <= normDists.length - 2; split += 2) {
      const zhPrefix = generateChineseSpatialHypotheses(normDists.slice(0, split), lexicon, adapter);
      if (zhPrefix.length === 0) continue;
      const enSuffix = generateEnglishSpatialHypotheses(normDists.slice(split), lexicon);
      if (enSuffix.length === 0) continue;
      const bestZh = zhPrefix[0];
      const bestEn = enSuffix[0];
      const combinedRaw = bestZh.raw + bestEn.raw;
      const combinedLp = bestZh.spatialLogProb + bestEn.spatialLogProb;
      if (!candidateMap.has(combinedRaw) || combinedLp > candidateMap.get(combinedRaw)!.spatialLogProb) {
        candidateMap.set(combinedRaw, {
          raw: combinedRaw,
          spatialLogProb: combinedLp,
          priorBonus: bestZh.priorBonus + bestEn.priorBonus,
        });
      }
    }
  }

  if (candidateMap.size <= 1) {
    return { segments: baseSegments };
  }

  const hypotheses = Array.from(candidateMap.values())
    .sort(
      (a, b) =>
        b.spatialLogProb * SPATIAL_LAMBDA + b.priorBonus -
        (a.spatialLogProb * SPATIAL_LAMBDA + a.priorBonus)
    )
    .slice(0, MAX_EVAL_HYPOTHESES);

  // Ensure literal nearest-key baseline is always evaluated
  if (!hypotheses.some((h) => h.raw === targetTok.raw)) {
    hypotheses.push({ raw: targetTok.raw, spatialLogProb: 0, priorBonus: 0 });
  }

  interface EvaluatedHyp {
    hyp: SpatialHypothesis;
    segments: DecodedSegment[];
    jointScore: number;
  }

  const evaluated: EvaluatedHyp[] = [];
  for (const hyp of hypotheses) {
    const segs =
      hyp.raw === targetTok.raw
        ? baseSegments
        : decoder.decodeClause(
            tokens.map((t, i) => (i === lastWordIdx ? { ...t, raw: hyp.raw } : t)),
            effectiveOptions
          );
    const lmScore = scoreDecodedSegments(segs, lexicon, adapter);
    const trailingSeg = segs[segs.length - 1];
    const spatialLambda = trailingSeg?.lang === 'en' ? 2.4 : SPATIAL_LAMBDA;
    const jointScore = lmScore + spatialLambda * hyp.spatialLogProb;
    evaluated.push({ hyp, segments: segs, jointScore });
  }

  evaluated.sort((a, b) => b.jointScore - a.jointScore);
  const best = evaluated[0];
  if (!best) {
    return { segments: baseSegments };
  }

  // Merge high-scoring cross-key spatial runner-ups into the final segment's alternatives
  // so BOTH the Honeycomb Radial Picker (Ring 1) and OpenJev Layer 2 can disambiguate them!
  const winnerSegments = best.segments.map((s) => ({
    ...s,
    alternatives: [...s.alternatives],
  }));
  const lastWinSeg = winnerSegments[winnerSegments.length - 1];
  if (lastWinSeg && !lastWinSeg.userLocked) {
    for (let i = 1; i < evaluated.length; i++) {
      const altEval = evaluated[i];
      if (best.jointScore - altEval.jointScore > 5.5) break;
      const altLastSeg = altEval.segments[altEval.segments.length - 1];
      if (!altLastSeg || altLastSeg.lang === 'raw' || altLastSeg.lang === 'punct') continue;
      // Only merge when segment count matches so replacement aligns cleanly
      if (
        altEval.segments.length === winnerSegments.length &&
        altLastSeg.text !== lastWinSeg.text &&
        !lastWinSeg.alternatives.includes(altLastSeg.text)
      ) {
        // Insert right after top-1 so Honeycomb Ring 1 displays it nearest to center!
        lastWinSeg.alternatives.splice(1, 0, altLastSeg.text);
        if (best.jointScore - altEval.jointScore <= 3.2) {
          lastWinSeg.uncertain = true;
        }
      }
    }
  }

  return {
    segments: winnerSegments,
    resolvedLastRaw: best.hyp.raw,
  };
}

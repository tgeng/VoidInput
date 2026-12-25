import {
  JointDecoder,
  type ClauseToken,
  type DecodeOptions,
} from './decoder';
import {
  scoreChineseBigram,
  scoreChineseBos,
  scoreChineseBos2,
  scoreChineseTrigram,
} from './bigram';
import type { ShuangpinAdapter } from './shuangpin';
import { getQuanpinIndex, type QuanpinIndex } from './quanpin';
import type { UserLexicon } from './user-lexicon';
import { preserveUserCasing } from '../shared/constants';
import type { DecodedSegment, LexiconData } from '../shared/types';

export interface TouchKeyCandidate {
  key: string;
  /** Natural log probability (<= 0; nearest key is typically near 0, neighbors negative) */
  logProb: number;
}

/** Ranked spatial key candidates for a single touch tap (descending by logProb) */
export type TouchKeyDistribution = TouchKeyCandidate[];

export interface SpatialDecodeOptions extends DecodeOptions {
  /** Committed text immediately preceding the active clause for cross-clause Bigram/Trigram scoring */
  leftContext?: string;
  /** Parallel per-token spatial touch streams (enables Bayesian Space/Period vs adjacent-letter merges) */
  tokenTouchStreams?: (TouchKeyDistribution[] | null)[];
}

interface SpatialHypothesis {
  raw: string;
  /** Optional multi-token replacement for the target word (e.g. "indo" -> ["i", " ", "do"]) */
  splitTokens?: ClauseToken[];
  /** Number of original taps consumed by a boundary token (Space/Period) in `splitTokens` for fair tap-coverage parity */
  replacedBoundaryTaps?: number;
  /** Optional full-clause token replacement (e.g. merging ambiguous Space/Period into adjacent word) */
  fullTokens?: ClauseToken[];
  /** Optional aligned touch streams when `fullTokens` replaces the clause token sequence */
  fullTokenTouchStreams?: (TouchKeyDistribution[] | null)[];
  spatialLogProb: number;
  priorBonus: number;
  lastText?: string;
  prev2Text?: string;
}

const MAX_CANDIDATES_PER_TAP = 4;
const MAX_PAIR_SPATIAL_DROP = -4.5;
const MAX_CHINESE_BEAM = 20;
const MAX_EVAL_HYPOTHESES = 10;
const SPATIAL_LAMBDA = 3.2;

function extractTrailingChineseContext(leftContext?: string): string {
  if (!leftContext) return '';
  const trimmed = leftContext.trimEnd();
  if (!trimmed) return '';
  const match = trimmed.match(/[\u4e00-\u9fff]{1,4}$/);
  return match ? match[0] : '';
}

function normalizeDist(dist: TouchKeyDistribution | undefined, fallbackChar: string): TouchKeyDistribution {
  if (!dist || dist.length === 0) {
    return [{ key: fallbackChar, logProb: 0 }];
  }
  const topLog = dist[0].logProb;
  const kept: TouchKeyDistribution = [];
  let alphaCount = 0;
  for (const c of dist) {
    const isBoundary = c.key === ' ' || c.key === '.';
    if (isBoundary) {
      kept.push({ key: c.key, logProb: Math.min(0, c.logProb - topLog) });
    } else if (alphaCount < MAX_CANDIDATES_PER_TAP) {
      alphaCount++;
      kept.push({ key: c.key, logProb: Math.min(0, c.logProb - topLog) });
    }
  }
  return kept.length > 0 ? kept : [{ key: fallbackChar, logProb: 0 }];
}

function findBoundaryLogProb(dist: TouchKeyDistribution | undefined, boundaryKey: ' ' | '.'): number | null {
  if (!dist) return null;
  for (let i = 1; i < dist.length; i++) {
    if (dist[i].key === boundaryKey) return dist[i].logProb;
  }
  return null;
}

function getBoundaryAlphaNeighbors(
  dist: TouchKeyDistribution | undefined,
  minRelLogProb = -2.4
): TouchKeyCandidate[] {
  if (!dist || dist.length < 2) return [];
  const topLog = dist[0].logProb;
  const out: TouchKeyCandidate[] = [];
  for (let i = 1; i < dist.length; i++) {
    const c = dist[i];
    if (!/^[a-zA-Z]$/.test(c.key)) continue;
    const relLp = Math.min(0, c.logProb - topLog);
    if (relLp >= minRelLogProb) {
      out.push({ key: c.key, logProb: relLp });
    }
  }
  out.sort((a, b) => b.logProb - a.logProb);
  return out.slice(0, 2);
}

/**
 * Generate plausible Shuangpin Chinese raw keystroke hypotheses from a sequence of
 * probabilistic touch distributions using syllable legality pruning + dictionary phrase
 * & statistical Bigram/Trigram/BOS bonuses.
 */
function generateChineseSpatialHypotheses(
  dists: TouchKeyDistribution[],
  lexicon: LexiconData,
  adapter: ShuangpinAdapter,
  initialLeftZh = ''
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
      adapter,
      windowStart === 0 ? initialLeftZh : ''
    );
    return subHyps.map((h) => ({
      raw: prefixRaw + h.raw + suffixRaw,
      spatialLogProb: h.spatialLogProb,
      priorBonus: h.priorBonus,
    }));
  }

  const initLast = initialLeftZh ? initialLeftZh.slice(-1) : '';
  const initPrev2 = initialLeftZh.length >= 2 ? initialLeftZh.slice(-2, -1) : '';
  let beam: SpatialHypothesis[] = [
    { raw: '', spatialLogProb: 0, priorBonus: 0, lastText: initLast, prev2Text: initPrev2 },
  ];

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
    validPairs.sort(
      (a, b) => b.lp * SPATIAL_LAMBDA + b.charFreq * 0.45 - (a.lp * SPATIAL_LAMBDA + a.charFreq * 0.45)
    );
    const prunedPairs = validPairs.slice(0, 7);

    const nextBeam: SpatialHypothesis[] = [];
    for (const state of beam) {
      for (const pair of prunedPairs) {
        const nextRaw = state.raw + pair.syl;
        const nextLp = state.spatialLogProb + pair.lp;
        let bonus = state.priorBonus + pair.charFreq * 0.35;
        let nextLastText = pair.topChar;
        const nextPrev2Text = state.lastText ?? '';

        if (pos === 0 && !initialLeftZh && pair.topChar) {
          bonus += scoreChineseBos(pair.topChar) * 0.6;
        } else if (state.lastText && pair.topChar) {
          bonus += scoreChineseBigram(state.lastText, pair.topChar) * 0.65;
          bonus += scoreChineseTrigram(state.prev2Text ?? '', state.lastText, pair.topChar) * 0.6;
          if (pos === 2 && !initialLeftZh) {
            bonus += scoreChineseBos2(state.lastText, pair.topChar) * 0.55;
          }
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
          prev2Text: nextPrev2Text,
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
 * Generate plausible Quanpin (full-pinyin) Chinese raw keystroke hypotheses by substituting
 * 1 or 2 spatially ambiguous touch taps within the active window and checking syllable
 * segmentability + lexicon phrase/char/bigram priors.
 */
function generateQuanpinSpatialHypotheses(
  dists: TouchKeyDistribution[],
  lexicon: LexiconData,
  quanpin: QuanpinIndex,
  initialLeftZh = ''
): SpatialHypothesis[] {
  const len = dists.length;
  if (len < 2) return [];

  // Keep long continuous Quanpin runs bounded to an active 14-char window for <1ms latency
  if (len > 18) {
    const windowStart = len - 14;
    const prefixRaw = dists
      .slice(0, windowStart)
      .map((d) => (d[0]?.key ?? '').toLowerCase())
      .join('');
    const subHyps = generateQuanpinSpatialHypotheses(
      dists.slice(windowStart),
      lexicon,
      quanpin,
      ''
    );
    return subHyps.map((h) => ({
      raw: prefixRaw + h.raw,
      spatialLogProb: h.spatialLogProb,
      priorBonus: h.priorBonus,
    }));
  }

  const nearestLower = dists.map((d) => (d[0]?.key ?? '').toLowerCase()).join('');
  if (!/^[a-z']+$/.test(nearestLower)) return [];

  const results = new Map<string, SpatialHypothesis>();
  const initLast = initialLeftZh ? initialLeftZh.slice(-1) : '';

  const considerQuanpin = (cand: string, spatialLp: number) => {
    if (!quanpin.canSegmentFull(cand)) return;
    const seg = quanpin.segmentQuick(cand);
    if (!seg || seg.canons.length === 0) return;

    const fullCanon = seg.canons.join('');
    let prior = 0;
    const fullPhrase = lexicon.phrases[fullCanon]?.[0];
    if (fullPhrase) {
      prior = 7.5 * seg.canons.length + fullPhrase[1] * 1.1;
    } else {
      let prevCh = initLast;
      let i = 0;
      while (i < seg.canons.length) {
        if (i + 1 < seg.canons.length) {
          const p2 = lexicon.phrases[seg.canons[i] + seg.canons[i + 1]]?.[0];
          if (p2) {
            prior += 10.0 + p2[1] * 0.9;
            if (prevCh) prior += scoreChineseBigram(prevCh, p2[0]) * 1.0;
            prevCh = [...p2[0]].slice(-1)[0] ?? '';
            i += 2;
            continue;
          }
        }
        const c1 = lexicon.chars[seg.canons[i]]?.[0];
        if (c1) {
          prior += 1.8 + c1[1] * 0.55;
          if (prevCh) prior += scoreChineseBigram(prevCh, c1[0]) * 0.9;
          prevCh = c1[0];
        } else {
          prior -= 3.0;
        }
        i += 1;
      }
    }
    // Slight penalty for accidental single-letter vowel syllables ('a', 'e', 'o')
    for (const s of seg.syllables) {
      if (s.length === 1) prior -= 1.8;
    }

    const existing = results.get(cand);
    if (!existing || spatialLp > existing.spatialLogProb) {
      results.set(cand, {
        raw: cand,
        spatialLogProb: spatialLp,
        priorBonus: prior,
      });
    }
  };

  considerQuanpin(nearestLower, 0);

  const altPositions: Array<{ idx: number; alts: TouchKeyCandidate[] }> = [];
  for (let i = 0; i < len; i++) {
    if (nearestLower[i] === "'") continue;
    const alts = dists[i]
      .slice(1)
      .filter((c) => c.logProb >= -3.4 && /^[a-zA-Z]$/.test(c.key));
    if (alts.length > 0) {
      altPositions.push({ idx: i, alts: alts.slice(0, 3) });
    }
  }

  // 1-position spatial substitutions (e.g. "nihap" -> "nihao", "womrn" -> "women", "zhpngguo" -> "zhongguo")
  for (const pos of altPositions) {
    for (const alt of pos.alts) {
      const cand =
        nearestLower.slice(0, pos.idx) +
        alt.key.toLowerCase() +
        nearestLower.slice(pos.idx + 1);
      considerQuanpin(cand, alt.logProb);
    }
  }

  // 2-position spatial substitutions (top 6 most ambiguous taps)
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
          if (lp < -4.2) continue;
          const cand =
            nearestLower.slice(0, first.idx) +
            a1.key.toLowerCase() +
            nearestLower.slice(first.idx + 1, second.idx) +
            a2.key.toLowerCase() +
            nearestLower.slice(second.idx + 1);
          considerQuanpin(cand, lp);
        }
      }
    }
  }

  return Array.from(results.values())
    .sort(
      (a, b) =>
        b.spatialLogProb * SPATIAL_LAMBDA + b.priorBonus -
        (a.spatialLogProb * SPATIAL_LAMBDA + a.priorBonus)
    )
    .slice(0, 6);
}

/**
 * Generate plausible English word hypotheses by substituting 1 or 2 uncertain touch
 * positions with high-probability spatial neighbor keys and probing the English lexicon.
 */
function lookupLearnedEnglish(
  userLexicon: UserLexicon | null | undefined,
  lower: string
): { text: string; count: number; boost: number } | null {
  if (!userLexicon || !lower || !/^[a-z0-9_.'/-]+$/i.test(lower)) return null;
  const learned = userLexicon.getLearnedCandidates(lower);
  if (learned.length === 0) return null;
  let bestEn: { text: string; count: number } | null = null;
  let bestZhWeight = -Infinity;
  for (const item of learned) {
    if (/[\u4e00-\u9fff]/.test(item.text)) {
      if (item.count > bestZhWeight) bestZhWeight = item.count;
    } else if (!bestEn && /^[A-Za-z0-9_.'/-]+$/.test(item.text)) {
      bestEn = item;
    }
  }
  if (!bestEn || bestZhWeight >= bestEn.count) return null;
  return {
    text: bestEn.text,
    count: bestEn.count,
    boost: userLexicon.getUnigramBoost(lower, bestEn.text),
  };
}

function generateEnglishSpatialHypotheses(
  dists: TouchKeyDistribution[],
  lexicon: LexiconData,
  userLexicon?: UserLexicon | null
): SpatialHypothesis[] {
  const len = dists.length;
  if (len < 2 || len > 16) return [];

  const nearestChars = dists.map((d) => d[0].key);
  const nearestRaw = nearestChars.join('');
  const nearestLower = nearestRaw.toLowerCase();
  const isShortAllCapsAcronym =
    len <= 5 && nearestRaw === nearestRaw.toUpperCase() && /^[A-Z]+$/.test(nearestRaw);
  const hasInternalUpper = /[a-z][A-Z]/.test(nearestRaw);

  const results = new Map<string, SpatialHypothesis>();

  const considerWord = (candidateLower: string, spatialLp: number) => {
    const entry = lexicon.english[candidateLower];
    const learnedEn =
      candidateLower.length >= 3 || spatialLp === 0
        ? lookupLearnedEnglish(userLexicon, candidateLower)
        : null;
    if (!entry && !learnedEn) return;
    const rawWithCase = preserveUserCasing(nearestRaw, candidateLower);
    const existing = results.get(candidateLower);
    const baseFreq = entry ? entry[1] : 15.5;
    const effectiveFreq = learnedEn
      ? Math.max(baseFreq, candidateLower.length >= 3 ? 15.5 : baseFreq) + learnedEn.boost
      : baseFreq;
    const priorBonus = effectiveFreq * 1.15;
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

  // Never spatially rewrite intentional ALL-CAPS acronyms (PR, UI, AI, API) or camelCase/PascalCase (VoidInput, MyApp, iOS)
  if (isShortAllCapsAcronym || hasInternalUpper) {
    return Array.from(results.values());
  }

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
 * Generate Gboard-style Missing-Space, Bayesian spatial-Space (`i[n≈ ]do -> i do`,
 * `womn[n≈ ]mac -> 我们 Mac`), and spatial-Period (`done[m≈.] -> done.`) split hypotheses
 * for touchscreen input.
 *
 * Strictly guarded so exact high-frequency English words and valid complete Chinese phrases
 * are never disrupted.
 */
function generateEnglishSpaceSplitHypotheses(
  raw: string,
  lexicon: LexiconData,
  preferEnglishContext: boolean,
  normDists?: TouchKeyDistribution[],
  decoder?: JointDecoder,
  adapter?: ShuangpinAdapter,
  quanpin?: QuanpinIndex | null,
  userLexicon?: UserLexicon | null
): SpatialHypothesis[] {
  const len = raw.length;
  if (len < 3 || len > 18 || !/^[a-zA-Z]+$/.test(raw)) return [];
  // Never split camelCase/PascalCase identifiers (VoidInput, MyApp, useState) or ALL-CAPS acronyms/words (REACT, GITHUB)
  if (/[a-z][A-Z]/.test(raw) || (raw === raw.toUpperCase() && /[A-Z]/.test(raw))) return [];
  const lower = raw.toLowerCase();
  const exactEntry = lexicon.english[lower];
  if (exactEntry && exactEntry[1] >= 6.5) return [];
  const overridingWeakExact = Boolean(exactEntry);

  const isInitCap = raw[0] >= 'A' && raw[0] <= 'Z';
  const applyInitCap = (w: string): string =>
    isInitCap && w.length > 0 ? w[0].toUpperCase() + w.slice(1) : w;

  const isStrongEnPart = (w: string, allowSingleWordPronoun = false): number | null => {
    if (w.length === 1) {
      if (allowSingleWordPronoun && (w === 'i' || w === 'a')) {
        return lexicon.english[w]?.[1] ?? 15.0;
      }
      return null;
    }
    const entry = lexicon.english[w];
    const learned = !entry ? lookupLearnedEnglish(userLexicon, w) : null;
    if (!entry && !learned) return null;
    const freq = entry ? entry[1] : 13.5;
    if (overridingWeakExact) {
      return w.length >= 3 && freq >= 10.0 ? freq : null;
    }
    if (w.length === 2) return freq >= 9.0 ? freq : null;
    if (w.length === 3) return freq >= 8.2 ? freq : null;
    return freq >= 7.2 ? freq : null;
  };

  const isValidZhPart = (w: string): number | null => {
    if (w.length < 2) return null;
    if (quanpin) {
      if (!quanpin.canSegmentFull(w)) return null;
      const seg = quanpin.segmentQuick(w);
      if (!seg || seg.canons.length === 0) return null;
      const phrase = lexicon.phrases[seg.canons.join('')]?.[0];
      return phrase ? 12.0 + phrase[1] * 0.5 : 8.5 + seg.canons.length * 1.5;
    }
    if (!adapter || w.length % 2 !== 0 || adapter.hasIllegalPair(w)) return null;
    const canon = adapter.toCanonicalSequence(w) ?? w;
    const phrase = lexicon.phrases[canon]?.[0];
    if (phrase) return 12.0 + phrase[1] * 0.5;
    const firstChar = lexicon.chars[canon.slice(0, 2)]?.[0];
    return firstChar ? 8.0 + firstChar[1] * 0.35 : null;
  };

  const wholeIsValidZh = isValidZhPart(lower) !== null;
  const results: SpatialHypothesis[] = [];
  const seen = new Set<string>();

  const pushSplit = (
    w1: string,
    w2: string,
    f1: number,
    f2: number,
    spatialPenalty: number,
    replacedBoundaryTaps = 0
  ) => {
    const key = `${w1} ${w2}`;
    if (seen.has(key)) return;
    seen.add(key);
    const c1 = applyInitCap(w1);
    results.push({
      raw: `${c1} ${w2}`,
      splitTokens: [
        { kind: 'word', raw: c1 },
        { kind: 'space', raw: ' ' },
        { kind: 'word', raw: w2 },
      ],
      ...(replacedBoundaryTaps > 0 ? { replacedBoundaryTaps } : {}),
      spatialLogProb: spatialPenalty,
      priorBonus: (f1 + f2) * 0.65,
    });
  };

  // 1. Direct missing-Space split: w1 + w2 (e.g. thankyou -> thank you, ofthe -> of the)
  //    Carries a real omitted-keystroke prior so a measured Space-border tap (`i[n≈ ]do -> I do`)
  //    beats inventing a phantom omitted Space (`in do`), while still easily fixing OOV `thankyou`.
  if (len >= 4) {
    const missingSpaceLp = preferEnglishContext ? -1.4 : -1.9;
    for (let i = 2; i <= len - 2; i++) {
      const w1 = lower.slice(0, i);
      const w2 = lower.slice(i);
      const f1 = isStrongEnPart(w1, false);
      if (f1 === null) continue;
      const f2 = isStrongEnPart(w2, false);
      if (f2 === null) continue;
      pushSplit(w1, w2, f1, f2, missingSpaceLp, 0);
    }
  }

  // 2. Bayesian Spatial Space-split: tap at index `i` has measured Space likelihood in `normDists[i]`
  //    (handles `i[n≈ ]do -> I do`, `a[v≈ ]cat -> a cat`, `in[n≈ ]the -> in the`, `womn[n≈ ]mac -> 我们 Mac`!)
  const hasDists = Boolean(normDists && normDists.length === len);
  if (hasDists && len >= 3) {
    const spacePriorOffset = preferEnglishContext ? -0.2 : -0.35;
    for (let i = 1; i <= len - 2; i++) {
      const spaceLp = findBoundaryLogProb(normDists![i], ' ');
      if (spaceLp === null || spaceLp < -3.2) continue;
      const w1 = lower.slice(0, i);
      const w2 = lower.slice(i + 1);
      const effLp = spaceLp + spacePriorOffset;

      // 2a. English + English (including 1-letter `I` / `a`, e.g. `indo -> I do`, `inba -> in a`)
      const allowW1Single = w1.length === 1 && (w1 === 'i' || w1 === 'a') && w2.length >= 2;
      const allowW2Single = w2.length === 1 && (w2 === 'a' || w2 === 'i') && w1.length >= 2;
      const f1En = isStrongEnPart(w1, allowW1Single);
      const f2En = isStrongEnPart(w2, allowW2Single);
      if (f1En !== null && f2En !== null) {
        // Require stronger second word when splitting off a 1-letter pronoun to avoid rare-word false splits
        const singleGuardOk =
          (!allowW1Single || f2En >= 8.0) && (!allowW2Single || f1En >= 9.0);
        if (singleGuardOk) {
          pushSplit(w1, w2, f1En, f2En, effLp, 1);
          continue;
        }
      }

      // 2b. Mixed Chinese + English or English + Chinese when unsplit raw isn't already valid Chinese
      if (!wholeIsValidZh) {
        const f1Zh = isValidZhPart(w1);
        if (f1Zh !== null && f2En !== null && w2.length >= 2) {
          pushSplit(w1, w2, f1Zh, f2En, effLp, 1);
          continue;
        }
        const f2Zh = isValidZhPart(w2);
        if (f1En !== null && w1.length >= 2 && f2Zh !== null) {
          pushSplit(w1, w2, f1En, f2Zh, effLp, 1);
        }
      }
    }
  }

  // 3. Fallback accidental bottom-row `b`/`n`/`v` tapped instead of Spacebar when no spatial Space
  //    geometry is attached (e.g. headless tests or desktop touch streams without boundary rects).
  if (len >= 5) {
    const bnvSpaceLp = preferEnglishContext ? -1.0 : -1.55;
    for (let i = 2; i <= len - 3; i++) {
      const mid = lower[i];
      if (mid !== 'b' && mid !== 'n' && mid !== 'v') continue;
      const w1 = lower.slice(0, i);
      const w2 = lower.slice(i + 1);
      const f1 = isStrongEnPart(w1, false);
      if (f1 === null) continue;
      const f2 = isStrongEnPart(w2, false);
      if (f2 === null) continue;
      pushSplit(w1, w2, f1, f2, bnvSpaceLp, 1);
    }
  }

  // 4. Bayesian Spatial Period-split: trailing key (e.g. low-right `m`) has strong Period likelihood
  //    and unsplit raw is neither an English word, an English prefix, nor valid Chinese (`done[m≈.] -> done.`).
  if (hasDists && len >= 3 && !wholeIsValidZh && !overridingWeakExact) {
    const dotLp = findBoundaryLogProb(normDists![len - 1], '.');
    if (dotLp !== null && dotLp >= -2.2) {
      const isEnPrefix = decoder ? decoder.isValidEnglishPrefix(lower) : false;
      if (!isEnPrefix) {
        const w1 = lower.slice(0, len - 1);
        const f1 = isStrongEnPart(w1, w1 === 'i') ?? isValidZhPart(w1);
        if (f1 !== null) {
          const c1 = applyInitCap(w1);
          const key = `${c1}.`;
          if (!seen.has(key)) {
            seen.add(key);
            results.push({
              raw: key,
              splitTokens: [
                { kind: 'word', raw: c1 },
                { kind: 'punct', raw: '.' },
              ],
              replacedBoundaryTaps: 1,
              spatialLogProb: dotLp - 0.5,
              priorBonus: f1 * 0.75,
            });
          }
        }
      }
    }
  }

  results.sort(
    (a, b) =>
      b.spatialLogProb * 2.4 + b.priorBonus - (a.spatialLogProb * 2.4 + a.priorBonus)
  );
  return results.slice(0, 4);
}

/**
 * Score a decoded segment array for Bayesian spatial-LM reranking.
 * Rewards valid dictionary phrases, fluent Chinese/English words, statistical Chinese
 * inter-segment Bigram/Trigram & BOS-1/BOS-2 priors, and penalizes raw/OOV splits.
 */
const SHORT_GLUED_EN_ACRONYMS = new Set([
  'ui', 'ai', 'pr', 'go', 'js', 'ts', 'db', 'os', 'io', 'ip', 'id', 'ok', 'ci', 'cd',
]);

function scoreDecodedSegments(
  segments: DecodedSegment[],
  lexicon: LexiconData,
  adapter: ShuangpinAdapter,
  initialLeftZh = '',
  gluedToInitialLeftZh = false,
  gluedAscii?: {
    leftRaw: string;
    rightRaw: string;
    blockedRight: boolean;
    isSpatialSlip?: boolean;
  },
  quanpin: QuanpinIndex | null = null,
  userLexicon?: UserLexicon | null
): number {
  let score = 0;
  let prevZhText = initialLeftZh ? initialLeftZh.slice(-2) : '';
  let prev2ZhText = initialLeftZh.length >= 3 ? initialLeftZh.slice(-4, -2) : '';
  let prevZhIsGlued = gluedToInitialLeftZh && Boolean(prevZhText);
  let sawAnyContent = Boolean(initialLeftZh);
  let zhSegIndex = initialLeftZh ? 2 : 0;

  for (let segIdx = 0; segIdx < segments.length; segIdx++) {
    const seg = segments[segIdx];
    if (seg.lang === 'punct') {
      prevZhText = '';
      prev2ZhText = '';
      prevZhIsGlued = false;
      zhSegIndex = 0;
      continue;
    }
    if (seg.lang === 'raw') {
      const lowerRaw = seg.raw.toLowerCase();
      const nextSeg = segIdx + 1 < segments.length ? segments[segIdx + 1] : undefined;
      const prevSeg = segIdx > 0 ? segments[segIdx - 1] : undefined;
      const isStandaloneSingleEnWord =
        (lowerRaw === 'i' || lowerRaw === 'a') &&
        ((segIdx === segments.length - 1 && Boolean(gluedAscii?.blockedRight)) ||
          (nextSeg?.lang === 'en' && Boolean(nextSeg.spaceBefore)) ||
          (prevSeg?.lang === 'en' && Boolean(seg.spaceBefore)));
      if (isStandaloneSingleEnWord) {
        const singleFreq = lowerRaw === 'i' ? 14.5 : 14.0;
        score += 2.0 + 2.75 + singleFreq * 1.15 + 1.5;
      } else {
        score -= 10.0 + seg.raw.length * 1.5;
      }
      prevZhText = '';
      prev2ZhText = '';
      prevZhIsGlued = false;
      sawAnyContent = true;
      zhSegIndex = 2;
      continue;
    }
    if (seg.lang === 'en') {
      const lowerRaw = seg.raw.toLowerCase();
      const entry = lexicon.english[seg.text.toLowerCase()] ?? lexicon.english[lowerRaw];
      const learnedEn = lookupLearnedEnglish(userLexicon, lowerRaw);
      const leftGlueRaw = segIdx === 0 && !seg.spaceBefore ? (gluedAscii?.leftRaw ?? '') : '';
      const rightGlueRaw =
        segIdx === segments.length - 1 && !gluedAscii?.blockedRight
          ? (gluedAscii?.rightRaw ?? '')
          : '';
      const isAlphaGlue =
        (leftGlueRaw.length > 0 || rightGlueRaw.length > 0) && /^[A-Za-z]+$/.test(seg.text);
      const hasStandaloneAllCapsLeft =
        rightGlueRaw.length === 0 &&
        seg.raw === lowerRaw &&
        ((leftGlueRaw.length >= 2 && /^[A-Z]+$/.test(leftGlueRaw)) ||
          leftGlueRaw === 'I' ||
          leftGlueRaw === 'A');
      const combinedLower = isAlphaGlue
        ? `${leftGlueRaw.toLowerCase()}${seg.text.toLowerCase()}${rightGlueRaw.toLowerCase()}`
        : '';
      const combinedEntry =
        isAlphaGlue && !hasStandaloneAllCapsLeft ? lexicon.english[combinedLower] : undefined;
      const leftStandalone = Boolean(leftGlueRaw && lexicon.english[leftGlueRaw.toLowerCase()]);
      const rightStandalone = Boolean(
        rightGlueRaw && lexicon.english[rightGlueRaw.toLowerCase()]
      );
      const isSlipAfterStandaloneLeft = Boolean(
        gluedAscii?.isSpatialSlip &&
          leftStandalone &&
          !rightGlueRaw &&
          seg.raw === lowerRaw &&
          seg.raw.length >= 2 &&
          seg.raw.length <= 3
      );
      const hasNonStandaloneGlue = Boolean(
        isAlphaGlue &&
          !hasStandaloneAllCapsLeft &&
          !combinedEntry &&
          ((leftGlueRaw && !leftStandalone) || (rightGlueRaw && !rightStandalone))
      );
      const isGluedShortNonAcronymEn =
        prevZhIsGlued &&
        !seg.spaceBefore &&
        !combinedEntry &&
        seg.raw === lowerRaw &&
        ((seg.raw.length === 2 && !SHORT_GLUED_EN_ACRONYMS.has(lowerRaw)) ||
          (seg.raw.length === 3 && (!entry || entry[1] < 8.0)));
      if (isGluedShortNonAcronymEn) {
        // A lowercase 2-letter non-acronym English token glued directly onto Chinese with NO space
        // (e.g. "能看懂ms" / "是ms") is almost certainly a spatial slip or transient live prefix,
        // NOT an intentional full English word — never award it a +19 full-word bonus!
        score -= 3.5;
      } else if (isSlipAfterStandaloneLeft) {
        // After a committed standalone English word (e.g. "program", "since", "thin", "deadlock"),
        // never let a spatial slip ("ne"->"me", "de"->"re", "ge"->"gs", "er"->"ed") hijack
        // a valid Chinese character, while still beating unmatched raw fallbacks.
        score += 1.0;
      } else if (combinedEntry) {
        const lenBonus = Math.min(seg.raw.length, 14) * 2.75;
        const glueRepairBonus =
          !leftStandalone && !rightStandalone
            ? 3.5
            : !leftStandalone || !rightStandalone
              ? 2.0
              : 0;
        const gluePenalty =
          leftStandalone || rightStandalone
            ? Math.max(
                0,
                Math.max(
                  leftStandalone ? lexicon.english[leftGlueRaw.toLowerCase()][1] : 0,
                  rightStandalone ? lexicon.english[rightGlueRaw.toLowerCase()][1] : 0
                ) - combinedEntry[1]
              ) * 0.5
            : 0;
        score +=
          2.0 +
          lenBonus +
          glueRepairBonus +
          combinedEntry[1] * 1.15 +
          seg.confidence * 2.0 -
          gluePenalty;
      } else if (hasNonStandaloneGlue && seg.raw.length <= 3) {
        // Short English token glued to a non-standalone fragment that doesn't form a valid combined
        // word (e.g. "fal"+"we", "ex"+"an"+"ple") must not outscore valid combined repairs.
        score += 1.0;
      } else if (entry || learnedEn) {
        // Scale valid dictionary & user-learned English words proportionally to keystroke coverage so
        // long exact words (e.g. "disassembly", "tplink") never lose to fragmented Chinese + short EN!
        const lenBonus = Math.min(seg.raw.length, 14) * 2.75;
        const canApplyStrongLearned =
          Boolean(learnedEn) &&
          (lowerRaw.length >= 3 || adapter.hasIllegalPair(lowerRaw) || seg.raw !== lowerRaw);
        const baseFreq = entry ? entry[1] : 15.5;
        const effectiveFreq = canApplyStrongLearned
          ? Math.max(baseFreq, 15.5) + learnedEn!.boost
          : entry
            ? entry[1] + (learnedEn?.boost ?? 0)
            : 1.0 + (learnedEn?.boost ?? 0);
        // Penalize unguided edit-distance spell-corrections (e.g. "ething" -> "thing") so an exact
        // spatial hypothesis (e.g. "something" via `so[dot≈m]ething`) always outscores a typo patch!
        const isEditSpellCorrection =
          !learnedEn &&
          seg.text.toLowerCase() !== lowerRaw &&
          !lexicon.english[lowerRaw];
        const spellPenalty = isEditSpellCorrection ? 20.0 : 0;
        score += 2.0 + lenBonus + effectiveFreq * 1.15 + seg.confidence * 2.0 - spellPenalty;
      } else if (
        (lowerRaw === 'i' || lowerRaw === 'a') &&
        ((segIdx === segments.length - 1 && Boolean(gluedAscii?.blockedRight)) ||
          (segments[segIdx + 1]?.lang === 'en' && Boolean(segments[segIdx + 1]?.spaceBefore)) ||
          (segments[segIdx - 1]?.lang === 'en' && Boolean(seg.spaceBefore)))
      ) {
        const singleFreq = lowerRaw === 'i' ? 14.5 : 14.0;
        score += 2.0 + 2.75 + singleFreq * 1.15 + seg.confidence * 2.0;
      } else {
        score += seg.raw.length <= 4 ? 1.0 : -4.0 - (seg.raw.length - 4) * 1.2;
      }
      prevZhText = '';
      prev2ZhText = '';
      prevZhIsGlued = false;
      sawAnyContent = true;
      zhSegIndex = 2;
      continue;
    }
    // Chinese segment
    const charLen = [...seg.text].length;
    const rawLower = (seg.isOneDrop && seg.canonicalRaw ? seg.canonicalRaw : seg.raw).toLowerCase();
    const canonRaw = quanpin
      ? (quanpin.canonicalizeSequenceForText(rawLower, seg.text, lexicon) ??
        quanpin.segmentQuick(rawLower)?.canons.join('') ??
        rawLower)
      : charLen >= 2
        ? (adapter.toCanonicalSequence(rawLower) ?? rawLower)
        : (adapter.toCanonicalPair(rawLower) ?? rawLower);
    const zhUserPhraseBoost =
      charLen >= 2 && userLexicon
        ? userLexicon.getUnigramBoost(canonRaw, seg.text, 'xiaohe')
        : 0;
    if (charLen >= 2) {
      const phraseList = lexicon.phrases[canonRaw];
      const matched = phraseList?.find(([p]) => p === seg.text);
      const freq = (matched ? matched[1] : 4.5) + zhUserPhraseBoost;
      // Multi-char phrases strongly dominate broken 1-char / 1+2 coincidences (e.g. 输入法 vs 术+突发)
      const longPhraseBonus = charLen >= 3 ? (charLen - 2) * 5.0 : 0;
      const quanpinCoverageBonus =
        quanpin && rawLower.length > charLen * 2
          ? Math.min(6.0, (rawLower.length - charLen * 2) * 0.9)
          : 0;
      score += 7.5 * charLen + longPhraseBonus + quanpinCoverageBonus + freq * 1.1 + seg.confidence * 2.5;
    } else {
      const charList = lexicon.chars[canonRaw];
      const matched = charList?.find(([c]) => c === seg.text);
      const freq = matched ? matched[1] : 1.0;
      score += 2.2 + freq * 0.75 + seg.confidence * 1.5;
    }
    if (prevZhText) {
      const bg = scoreChineseBigram(prevZhText, seg.text);
      const tg = scoreChineseTrigram(prev2ZhText, prevZhText, seg.text);
      const bos2 = zhSegIndex === 1 ? scoreChineseBos2(prevZhText, seg.text) : 0;
      const userBg = userLexicon
        ? userLexicon.getBigramBoost(prevZhText, canonRaw, seg.text, 'xiaohe')
        : 0;
      score += bg * 1.4 + tg * 1.2 + bos2 * 1.1 + userBg * 1.1;
      // Penalize unrelated 1-char Chinese salad (e.g. "地+萨+颂+恶") that lacks any phrase or bigram cohesion
      if (charLen === 1 && [...prevZhText].length === 1 && bg <= 0.1 && tg <= 0.1) {
        score -= 3.2;
      }
    } else if (!sawAnyContent) {
      score += scoreChineseBos(seg.text);
    }
    prev2ZhText = prevZhText;
    prevZhText = seg.text;
    prevZhIsGlued = true;
    sawAnyContent = true;
    zhSegIndex++;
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
  /** Effective clause tokens when a Bayesian Space/Period split or merge overrides literal tokens */
  resolvedTokens?: ClauseToken[];
  /** Aligned touch streams matching `resolvedTokens` */
  resolvedTokenTouchStreams?: (TouchKeyDistribution[] | null)[];
}

/**
 * Generate Bayesian merge hypotheses when a Space or Period tap landed near an adjacent
 * bottom-row letter (`c,v,b,n,m`, etc.) and `tokenTouchStreams` captured its alpha neighbors.
 *
 * Examples:
 * - `wom + [space≈n]` -> `womn` ("我们")
 * - `bu + [space≈n] + g` -> `bung` ("不能")
 * - `somethi + [space≈n] + g` -> `something`
 * - `so + [dot≈m] + ething` -> `something`
 * - `x + [dot≈m]` -> `xm` ("现")
 *
 * Guarded with a strong boundary prior whenever the unmerged baseline is already a clean,
 * complete Chinese/English word so intentional Space/Period taps (`不 `, `I `, `我。`, `I do`)
 * are never hijacked.
 */
function generateBoundaryMergeHypotheses(
  tokens: ClauseToken[],
  tokenTouchStreams: (TouchKeyDistribution[] | null)[] | undefined,
  baseSegments: DecodedSegment[],
  adapter: ShuangpinAdapter,
  isQuanpin: boolean
): SpatialHypothesis[] {
  if (!tokenTouchStreams || tokenTouchStreams.length !== tokens.length || tokens.length < 2) {
    return [];
  }

  // Only inspect an ambiguous Space or `.` at the end or immediately before the trailing word
  const minIdx = Math.max(1, tokens.length - 2);
  let bIdx = -1;
  let alphaAlts: TouchKeyCandidate[] = [];
  for (let i = tokens.length - 1; i >= minIdx; i--) {
    const tok = tokens[i];
    if (tok.kind !== 'space' && !(tok.kind === 'punct' && tok.raw === '.')) continue;
    if (tokens[i - 1]?.kind !== 'word') continue;
    const dist = tokenTouchStreams[i]?.[0];
    const alts = getBoundaryAlphaNeighbors(dist, -2.4);
    if (alts.length > 0) {
      bIdx = i;
      alphaAlts = alts;
      break;
    }
  }
  if (bIdx === -1 || alphaAlts.length === 0) return [];

  const leftTok = tokens[bIdx - 1];
  const rightTok =
    bIdx + 1 < tokens.length && tokens[bIdx + 1]?.kind === 'word' ? tokens[bIdx + 1] : null;
  const isPeriod = tokens[bIdx].kind === 'punct';

  // Detect whether the unmerged baseline has a broken/raw/dangling fragment adjacent to the boundary
  // (never treat standalone single-letter English pronouns `i`/`I`/`a`/`A` before Space as broken!)
  const isStandaloneSingleEnPronoun =
    leftTok.raw.length === 1 &&
    (leftTok.raw === 'i' || leftTok.raw === 'I' || leftTok.raw === 'a' || leftTok.raw === 'A');
  const tailSegs = baseSegments.slice(-3);
  const hasRawTail = tailSegs.some(
    (s) =>
      (s.lang === 'raw' &&
        !(
          rightTok === null &&
          s.raw.length === 1 &&
          (s.raw === 'i' || s.raw === 'I' || s.raw === 'a' || s.raw === 'A')
        )) ||
      (s.lang === 'en' && s.text.toLowerCase() !== s.raw.toLowerCase())
  );
  const leftIsOddBrokenShuangpin =
    !isQuanpin &&
    !isStandaloneSingleEnPronoun &&
    leftTok.raw.length % 2 === 1 &&
    /^[a-z]+$/.test(leftTok.raw) &&
    (leftTok.raw.length === 1 || adapter.isValidPair(leftTok.raw.slice(0, 2)));
  const rightIsDanglingSingle =
    rightTok !== null &&
    rightTok.raw.length === 1 &&
    !/^[iIaA]$/.test(rightTok.raw);
  const baselineBroken = hasRawTail || leftIsOddBrokenShuangpin || rightIsDanglingSingle;

  // Boundary prior: protect clean, already-complete words before a trailing Space/Period
  // (`不 `, `I `, `我。`, `so.`), while letting broken tails (`我m `, `x。`, `bu g`, `so.ething`)
  // heal immediately on their true Gaussian log-probability.
  const boundaryPriorPenalty =
    rightTok === null
      ? baselineBroken
        ? -0.15
        : isPeriod
          ? -4.5
          : -3.5
      : baselineBroken
        ? -0.1
        : -1.4;

  const leftStream = tokenTouchStreams[bIdx - 1];
  const rightStream = rightTok ? tokenTouchStreams[bIdx + 1] : null;
  const results: SpatialHypothesis[] = [];

  for (const alt of alphaAlts) {
    const altChar = alt.key.toLowerCase();
    const mergedRaw = `${leftTok.raw}${altChar}${rightTok ? rightTok.raw : ''}`;
    const mergedTok: ClauseToken = { kind: 'word', raw: mergedRaw };
    const afterIdx = rightTok ? bIdx + 2 : bIdx + 1;
    const fullTokens: ClauseToken[] = [
      ...tokens.slice(0, bIdx - 1),
      mergedTok,
      ...tokens.slice(afterIdx),
    ];

    const altDist: TouchKeyDistribution = [{ key: altChar, logProb: 0 }];
    const mergedStream: TouchKeyDistribution[] = [
      ...(leftStream && leftStream.length === leftTok.raw.length
        ? leftStream
        : Array.from(leftTok.raw, (ch) => [{ key: ch, logProb: 0 }])),
      altDist,
      ...(rightTok
        ? rightStream && rightStream.length === rightTok.raw.length
          ? rightStream
          : Array.from(rightTok.raw, (ch) => [{ key: ch, logProb: 0 }])
        : []),
    ];
    const fullTokenTouchStreams: (TouchKeyDistribution[] | null)[] = [
      ...tokenTouchStreams.slice(0, bIdx - 1),
      mergedStream,
      ...tokenTouchStreams.slice(afterIdx),
    ];

    results.push({
      raw: `__merge__:${bIdx}:${altChar}:${mergedRaw}`,
      fullTokens,
      fullTokenTouchStreams,
      spatialLogProb: alt.logProb + boundaryPriorPenalty,
      priorBonus: baselineBroken ? 10.0 : 0,
    });
  }

  return results;
}

/**
 * Bayesian Spatial × Language Model joint decoder for touchscreen input.
 *
 * When the active trailing word token carries per-tap 2D Gaussian key distributions (`touchStream`),
 * generates plausible cross-key Xiaohe & English hypotheses (plus missing-Space English split recovery),
 * evaluates them with `JointDecoder` + cross-clause Bigram/Trigram context, selects the joint MAP winner,
 * and merges close spatial competitors into `segment.alternatives` so BOTH the Honeycomb Radial Picker
 * and Layer 2 OpenJev can leverage spatial uncertainty!
 */
export function decodeClauseWithSpatialModel(
  decoder: JointDecoder,
  lexicon: LexiconData,
  tokens: ClauseToken[],
  lastWordTouchStream: TouchKeyDistribution[] | null | undefined,
  options: SpatialDecodeOptions = {}
): SpatialDecodeResult {
  const effectiveOptions: DecodeOptions = {
    ...options,
    touchMode: options.touchMode ?? true,
  };
  const adapter = decoder.getShuangpinAdapter();
  const isQuanpin = decoder.getPinyinScheme() === 'quanpin';
  const quanpin = isQuanpin ? getQuanpinIndex() : null;
  const baseSegments = decoder.decodeClause(tokens, effectiveOptions);
  if (tokens.length === 0) {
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
  const hasValidTouchStream = Boolean(
    lastWordTouchStream && lastWordTouchStream.length === targetTok.raw.length
  );
  const normDists = hasValidTouchStream
    ? lastWordTouchStream!.map((d, idx) => normalizeDist(d, targetTok.raw[idx] ?? ''))
    : [];
  // On long continuous Chinese streams (>16 keys), only scan the active spatial window (trailing
  // 12 keys or around the first illegal Xiaohe pair) so an old border tap 25 keys ago never forces
  // 5x redundant full-sentence re-decodes on every subsequent clean keystroke!
  let hasAnyAmbiguity = false;
  if (isQuanpin && normDists.length > 18) {
    const winStart = normDists.length - 14;
    for (let i = winStart; i < normDists.length; i++) {
      if (normDists[i].length > 1 && normDists[i][1].logProb >= -3.4) {
        hasAnyAmbiguity = true;
        break;
      }
    }
  } else if (!isQuanpin && normDists.length > 16) {
    const rawLower = targetTok.raw.toLowerCase();
    let firstIllegal = -1;
    for (let i = 0; i + 1 < rawLower.length; i += 2) {
      if (!adapter.isValidPair(rawLower.slice(i, i + 2))) {
        firstIllegal = i;
        break;
      }
    }
    const winStart =
      firstIllegal >= 0
        ? Math.max(0, Math.min(normDists.length - 16, firstIllegal - 4))
        : normDists.length - 12;
    const winEnd = Math.min(normDists.length, winStart + 16);
    for (let i = winStart; i < winEnd; i++) {
      if (normDists[i].length > 1 && normDists[i][1].logProb >= -3.4) {
        hasAnyAmbiguity = true;
        break;
      }
    }
  } else {
    hasAnyAmbiguity = normDists.some((d) => d.length > 1 && d[1].logProb >= -3.4);
  }

  const initialLeftZh = extractTrailingChineseContext(options.leftContext);
  const prevNonSpaceSeg =
    baseSegments.length >= 2 ? baseSegments[baseSegments.length - 2] : undefined;
  const preferEnSplit = Boolean(
    options.preferEnglishAfterSpace || prevNonSpaceSeg?.lang === 'en'
  );

  const userLexicon = decoder.getUserLexicon();
  const targetLower = targetTok.raw.toLowerCase();
  // Check if missing-Space / Bayesian Space-or-Period split recovery applies
  const exactEnEntry = lexicon.english[targetLower];
  const exactLearnedEn = lookupLearnedEnglish(userLexicon, targetLower);
  const enSplitHyps =
    effectiveOptions.touchMode && !exactLearnedEn && (!exactEnEntry || exactEnEntry[1] < 6.5)
      ? generateEnglishSpaceSplitHypotheses(
          targetTok.raw,
          lexicon,
          preferEnSplit,
          hasValidTouchStream ? normDists : undefined,
          decoder,
          adapter,
          quanpin,
          userLexicon
        )
      : [];

  // Check if an ambiguous Space or Period tap near bottom-row letters should merge into a word
  const boundaryMergeHyps = effectiveOptions.touchMode
    ? generateBoundaryMergeHypotheses(
        tokens,
        options.tokenTouchStreams,
        baseSegments,
        adapter,
        isQuanpin
      )
    : [];

  if (!hasAnyAmbiguity && enSplitHyps.length === 0 && boundaryMergeHyps.length === 0) {
    return { segments: baseSegments };
  }

  const candidateMap = new Map<string, SpatialHypothesis>();
  candidateMap.set(targetTok.raw, {
    raw: targetTok.raw,
    spatialLogProb: 0,
    priorBonus: 0,
  });

  if (hasAnyAmbiguity) {
    const targetHasUpper = /[A-Z]/.test(targetTok.raw);
    const targetStartsUpper = targetTok.raw.length > 0 && targetTok.raw[0] >= 'A' && targetTok.raw[0] <= 'Z';
    const firstUpperIdx = targetTok.raw.search(/[A-Z]/);

    // 1. Whole-token Chinese spatial search (NEVER run when token contains explicit uppercase!)
    if (!targetHasUpper) {
      const zhHyps = isQuanpin && quanpin
        ? generateQuanpinSpatialHypotheses(
            normDists,
            lexicon,
            quanpin,
            lastWordIdx === 0 ? initialLeftZh : ''
          )
        : generateChineseSpatialHypotheses(
            normDists,
            lexicon,
            adapter,
            lastWordIdx === 0 ? initialLeftZh : ''
          );
      for (const h of zhHyps.slice(0, 5)) {
        if (!candidateMap.has(h.raw) || h.spatialLogProb > candidateMap.get(h.raw)!.spatialLogProb) {
          candidateMap.set(h.raw, h);
        }
      }
    }

    // 2. Whole-token English spatial search
    for (const h of generateEnglishSpatialHypotheses(normDists, lexicon, userLexicon).slice(0, 5)) {
      if (!candidateMap.has(h.raw) || h.spatialLogProb > candidateMap.get(h.raw)!.spatialLogProb) {
        candidateMap.set(h.raw, h);
      }
    }

    // 3. Mixed Chinese-prefix + English-suffix spatial split (e.g. "womdysreavt" / "womenyongreavt" -> "我们用 React")
    // Never run when token starts with uppercase; when uppercase appears mid-token, Chinese prefix
    // must end strictly at or before the first uppercase character.
    const isExactLongEnWord =
      targetTok.raw.length >= 5 &&
      (lexicon.english[targetLower] !== undefined || exactLearnedEn !== null);
    if (!targetStartsUpper && normDists.length >= 6 && !isExactLongEnWord) {
      const minSplit = Math.max(2, normDists.length - (isQuanpin ? 14 : 16));
      const startSplit = isQuanpin ? minSplit : minSplit % 2 === 0 ? minSplit : minSplit + 1;
      const splitStep = isQuanpin ? 1 : 2;
      const maxSplit =
        firstUpperIdx > 0 ? Math.min(normDists.length - 2, firstUpperIdx) : normDists.length - 2;
      for (let split = startSplit; split <= maxSplit; split += splitStep) {
        const enSuffix = generateEnglishSpatialHypotheses(normDists.slice(split), lexicon, userLexicon);
        if (enSuffix.length === 0) continue;
        const zhPrefix = isQuanpin && quanpin
          ? generateQuanpinSpatialHypotheses(
              normDists.slice(0, split),
              lexicon,
              quanpin,
              lastWordIdx === 0 ? initialLeftZh : ''
            )
          : generateChineseSpatialHypotheses(
              normDists.slice(0, split),
              lexicon,
              adapter,
              lastWordIdx === 0 ? initialLeftZh : ''
            );
        if (zhPrefix.length === 0) continue;
        const bestZh = zhPrefix[0];
        const bestEn = enSuffix[0];
        const combinedRaw = bestZh.raw + bestEn.raw;
        const combinedLp = bestZh.spatialLogProb + bestEn.spatialLogProb;
        if (
          !candidateMap.has(combinedRaw) ||
          combinedLp > candidateMap.get(combinedRaw)!.spatialLogProb
        ) {
          candidateMap.set(combinedRaw, {
            raw: combinedRaw,
            spatialLogProb: combinedLp,
            priorBonus: bestZh.priorBonus + bestEn.priorBonus,
          });
        }
      }
    }
  }

  // 4. Missing-Space & Bayesian Space/Period split recovery
  for (const h of enSplitHyps) {
    if (!candidateMap.has(h.raw)) {
      candidateMap.set(h.raw, h);
    }
  }

  // 5. Bayesian ambiguous Space/Period -> adjacent letter merge recovery
  for (const h of boundaryMergeHyps) {
    if (!candidateMap.has(h.raw)) {
      candidateMap.set(h.raw, h);
    }
  }

  if (candidateMap.size <= 1) {
    return { segments: baseSegments };
  }

  const maxEvalForLen =
    targetTok.raw.length > 20 ? 3 : targetTok.raw.length > 12 ? 4 : 7;
  const hypotheses = Array.from(candidateMap.values())
    .sort(
      (a, b) =>
        b.spatialLogProb * SPATIAL_LAMBDA + b.priorBonus -
        (a.spatialLogProb * SPATIAL_LAMBDA + a.priorBonus)
    )
    .slice(0, maxEvalForLen);

  // Ensure boundary merge hypotheses & literal baseline are always evaluated
  for (const bm of boundaryMergeHyps) {
    if (!hypotheses.some((h) => h.raw === bm.raw)) {
      hypotheses.push(bm);
    }
  }
  if (!hypotheses.some((h) => h.raw === targetTok.raw && !h.splitTokens && !h.fullTokens)) {
    hypotheses.push({ raw: targetTok.raw, spatialLogProb: 0, priorBonus: 0 });
  }

  interface EvaluatedHyp {
    hyp: SpatialHypothesis;
    segments: DecodedSegment[];
    jointScore: number;
    effectiveTokens?: ClauseToken[];
  }

  const evaluated: EvaluatedHyp[] = [];
  for (const hyp of hypotheses) {
    let segs: DecodedSegment[];
    let effTokens: ClauseToken[] | undefined;
    if (hyp.fullTokens) {
      effTokens = hyp.fullTokens;
      segs = decoder.decodeClause(hyp.fullTokens, effectiveOptions);
    } else if (hyp.splitTokens) {
      effTokens = [
        ...tokens.slice(0, lastWordIdx),
        ...hyp.splitTokens,
        ...tokens.slice(lastWordIdx + 1),
      ];
      segs = decoder.decodeClause(effTokens, effectiveOptions);
    } else if (hyp.raw === targetTok.raw) {
      segs = baseSegments;
    } else {
      segs = decoder.decodeClause(
        tokens.map((t, i) => (i === lastWordIdx ? { ...t, raw: hyp.raw } : t)),
        effectiveOptions
      );
    }
    const gluedToLeftZh = Boolean(
      options.leftContext &&
        /[\u4e00-\u9fff]$/.test(options.leftContext) &&
        !options.preferEnglishAfterSpace
    );
    const trailingRawGlue = options.trailingContext?.match(/^([A-Za-z]+)/)?.[1] ?? '';
    const leftRawGlue = options.leftContext?.match(/([A-Za-z]+)$/)?.[1] ?? '';
    const activeTokensForGlue = effTokens ?? tokens;
    const lastActiveToken = activeTokensForGlue[activeTokensForGlue.length - 1];
    const blockedRight = Boolean(
      lastActiveToken && (lastActiveToken.kind !== 'word' || !lastActiveToken.raw)
    );
    const isSpatialSlip = Boolean(!hyp.splitTokens && !hyp.fullTokens && hyp.raw !== targetTok.raw);
    const lmScore = scoreDecodedSegments(segs, lexicon, adapter, initialLeftZh, gluedToLeftZh, {
      leftRaw: leftRawGlue,
      rightRaw: trailingRawGlue,
      blockedRight,
      isSpatialSlip,
    }, quanpin, userLexicon);
    const trailingSeg = segs[segs.length - 1];
    const spatialLambda = trailingSeg?.lang === 'en' ? 2.4 : SPATIAL_LAMBDA;
    // Credit tap-coverage parity when a real tap was decoded as Space/Period instead of inventing a phantom keystroke
    const tapCoverageCredit = (hyp.replacedBoundaryTaps ?? 0) * 2.75;
    const jointScore = lmScore + tapCoverageCredit + spatialLambda * hyp.spatialLogProb;
    evaluated.push({ hyp, segments: segs, jointScore, effectiveTokens: effTokens });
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
  const prevWinSeg = winnerSegments.length >= 2 ? winnerSegments[winnerSegments.length - 2] : undefined;
  const lastWinIsUpperEn = Boolean(
    lastWinSeg && lastWinSeg.lang === 'en' && /[A-Z]/.test(lastWinSeg.raw)
  );
  const gluedShortNonZh = Boolean(
    lastWinSeg &&
      (lastWinSeg.lang === 'en' || lastWinSeg.lang === 'raw') &&
      lastWinSeg.raw.length === 2 &&
      lastWinSeg.raw === lastWinSeg.raw.toLowerCase() &&
      !lastWinSeg.spaceBefore &&
      (prevWinSeg?.lang === 'zh' ||
        (winnerSegments.length === 1 &&
          options.leftContext &&
          /[\u4e00-\u9fff]$/.test(options.leftContext) &&
          !options.preferEnglishAfterSpace))
  );
  const altMergeMaxGap = gluedShortNonZh ? 9.0 : 5.5;
  if (lastWinSeg && !lastWinSeg.userLocked) {
    for (let i = 1; i < evaluated.length; i++) {
      const altEval = evaluated[i];
      if (best.jointScore - altEval.jointScore > altMergeMaxGap) break;
      const altLastSeg = altEval.segments[altEval.segments.length - 1];
      if (!altLastSeg || altLastSeg.lang === 'raw' || altLastSeg.lang === 'punct') continue;
      // Never pollute an explicit-uppercase English word with Chinese or case-only alternatives
      if (
        lastWinIsUpperEn &&
        (altLastSeg.lang === 'zh' ||
          altLastSeg.text.toLowerCase() === lastWinSeg.text.toLowerCase())
      ) {
        continue;
      }
      // Only merge when segment count matches so replacement aligns cleanly
      if (
        altEval.segments.length === winnerSegments.length &&
        altLastSeg.text !== lastWinSeg.text &&
        !lastWinSeg.alternatives.includes(altLastSeg.text)
      ) {
        // Insert right after top-1 so Honeycomb Ring 1 displays it nearest to center!
        lastWinSeg.alternatives.splice(1, 0, altLastSeg.text);
        if (
          !lastWinIsUpperEn &&
          (best.jointScore - altEval.jointScore <= 3.2 || (gluedShortNonZh && altLastSeg.lang === 'zh'))
        ) {
          lastWinSeg.uncertain = true;
        }
      }
    }
  }

  let resolvedTokenTouchStreams: (TouchKeyDistribution[] | null)[] | undefined;
  if (best.hyp.fullTokenTouchStreams) {
    resolvedTokenTouchStreams = best.hyp.fullTokenTouchStreams;
  } else if (best.hyp.splitTokens && options.tokenTouchStreams && options.tokenTouchStreams.length === tokens.length) {
    const splitStreams: (TouchKeyDistribution[] | null)[] = best.hyp.splitTokens.map((t) =>
      t.kind === 'word' ? Array.from(t.raw, (ch) => [{ key: ch, logProb: 0 }]) : null
    );
    resolvedTokenTouchStreams = [
      ...options.tokenTouchStreams.slice(0, lastWordIdx),
      ...splitStreams,
      ...options.tokenTouchStreams.slice(lastWordIdx + 1),
    ];
  }

  return {
    segments: winnerSegments,
    resolvedLastRaw: best.hyp.splitTokens || best.hyp.fullTokens ? undefined : best.hyp.raw,
    ...(best.effectiveTokens ? { resolvedTokens: best.effectiveTokens } : {}),
    ...(resolvedTokenTouchStreams ? { resolvedTokenTouchStreams } : {}),
  };
}


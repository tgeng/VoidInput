import type { LexiconData } from '../shared/types';

export interface SpellCandidate {
  word: string;
  lower: string;
  distance: number;
  freq: number;
  /** Underlying base-lexicon frequency (0 if hotword-only), unaffected by HOTWORD_BOOST */
  baseFreq: number;
  /** Underlying base-lexicon canonical casing when present in the base dictionary */
  baseWord?: string;
  score: number;
  isHotword: boolean;
  isCustomHotword?: boolean;
}

interface LexiconWordEntry {
  lower: string;
  word: string;
  freq: number;
}

interface HotwordEntry extends LexiconWordEntry {
  baseWord?: string;
  isCustomHotword: boolean;
}

const HOTWORD_BASE_FREQ = 16.0;
const HOTWORD_BOOST = 6.0;
const EDIT_DISTANCE_WEIGHT = 8.0;

/** Staggered QWERTY key coordinates (in key-width units) for touchscreen typo proximity scoring. */
const QWERTY_COORDS: Record<string, readonly [number, number]> = {
  q: [0, 0], w: [1, 0], e: [2, 0], r: [3, 0], t: [4, 0],
  y: [5, 0], u: [6, 0], i: [7, 0], o: [8, 0], p: [9, 0],
  a: [0.35, 1], s: [1.35, 1], d: [2.35, 1], f: [3.35, 1], g: [4.35, 1],
  h: [5.35, 1], j: [6.35, 1], k: [7.35, 1], l: [8.35, 1],
  z: [0.85, 2], x: [1.85, 2], c: [2.85, 2], v: [3.85, 2],
  b: [4.85, 2], n: [5.85, 2], m: [6.85, 2],
};

export function qwertyKeyDistance(a: string, b: string): number {
  const ca = QWERTY_COORDS[a.toLowerCase()];
  const cb = QWERTY_COORDS[b.toLowerCase()];
  if (!ca || !cb) return 99;
  const dx = ca[0] - cb[0];
  const dy = ca[1] - cb[1];
  return Math.hypot(dx, dy);
}

const QWERTY_ADJACENT_MAP: Record<string, readonly string[]> = (() => {
  const keys = Object.keys(QWERTY_COORDS);
  const map: Record<string, string[]> = {};
  for (const k of keys) {
    map[k] = keys
      .filter((other) => other !== k && qwertyKeyDistance(k, other) <= 1.45)
      .sort((a, b) => qwertyKeyDistance(k, a) - qwertyKeyDistance(k, b));
  }
  return map;
})();

/** Return physically adjacent QWERTY keys (<= 1.45 key-widths) ordered closest-first. */
export function getQwertyAdjacentKeys(ch: string): readonly string[] {
  return QWERTY_ADJACENT_MAP[ch.toLowerCase()] ?? [];
}

/**
 * Returns true if `a` and `b` have the same length and differ at exactly one index
 * whose letters are physical QWERTY neighbors (horizontal, vertical, or diagonal thumb slip).
 */
export function isQwertyNeighborSubstitution(a: string, b: string, maxRadius = 1.45): boolean {
  if (a.length !== b.length || a.length < 2) return false;
  let diffIdx = -1;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      if (diffIdx !== -1) return false;
      diffIdx = i;
    }
  }
  if (diffIdx === -1) return false;
  return qwertyKeyDistance(a[diffIdx], b[diffIdx]) <= maxRadius;
}

/**
 * Compute average QWERTY key distance across all substituted positions for same-length pairs.
 * Returns null if lengths differ or there are no differing positions.
 */
function sameLengthSubstitutionDistance(a: string, b: string): { count: number; maxDist: number } | null {
  if (a.length !== b.length) return null;
  let count = 0;
  let maxDist = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) {
      count++;
      const d = qwertyKeyDistance(a[i], b[i]);
      if (d > maxDist) maxDist = d;
    }
  }
  return count > 0 ? { count, maxDist } : null;
}

export interface SpellSuggestOptions {
  /** When true (touchscreen / mobile), rank QWERTY-adjacent substitutions & high-freq edit-2 candidates more aggressively */
  touchMode?: boolean;
}

/**
 * Optimal String Alignment (restricted Damerau-Levenshtein) distance.
 * Counts adjacent transpositions (e.g. "raect" <-> "react") as edit distance 1.
 */
export function osaDistance(a: string, b: string, maxDist = 2): number {
  const m = a.length;
  const n = b.length;
  if (a === b) return 0;
  if (Math.abs(m - n) > maxDist) return maxDist + 1;
  if (m === 0) return n;
  if (n === 0) return m;

  // 3 rolling rows of length n + 1
  let prev2 = new Int32Array(n + 1);
  let prev1 = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);

  for (let j = 0; j <= n; j++) {
    prev1[j] = j;
  }

  for (let i = 1; i <= m; i++) {
    curr[0] = i;
    const ai = a.charCodeAt(i - 1);
    const aiPrev = i > 1 ? a.charCodeAt(i - 2) : -1;

    for (let j = 1; j <= n; j++) {
      const bj = b.charCodeAt(j - 1);
      const cost = ai === bj ? 0 : 1;
      let d = prev1[j] + 1;
      const ins = curr[j - 1] + 1;
      const sub = prev1[j - 1] + cost;
      if (ins < d) d = ins;
      if (sub < d) d = sub;

      if (i > 1 && j > 1 && ai === b.charCodeAt(j - 2) && aiPrev === bj) {
        const trans = prev2[j - 2] + cost;
        if (trans < d) d = trans;
      }

      curr[j] = d;
    }

    const tmp = prev2;
    prev2 = prev1;
    prev1 = curr;
    curr = tmp;
  }

  return prev1[n];
}

function generateDeletes(word: string, maxDelete: number): string[] {
  const len = word.length;
  if (maxDelete <= 0 || len <= 1) return [];

  const results = new Set<string>();
  const del1: string[] = [];

  for (let i = 0; i < len; i++) {
    if (i > 0 && word[i] === word[i - 1]) continue;
    const d1 = word.slice(0, i) + word.slice(i + 1);
    if (d1.length > 0) {
      results.add(d1);
      if (maxDelete >= 2 && d1.length > 1) {
        del1.push(d1);
      }
    }
  }

  if (maxDelete >= 2) {
    for (let k = 0; k < del1.length; k++) {
      const w = del1[k];
      for (let j = 0; j < w.length; j++) {
        if (j > 0 && w[j] === w[j - 1]) continue;
        const d2 = w.slice(0, j) + w.slice(j + 1);
        if (d2.length > 0) {
          results.add(d2);
        }
      }
    }
  }

  return Array.from(results);
}

export class EnglishSpellChecker {
  private readonly entries: LexiconWordEntry[] = [];
  private readonly exactMap = new Map<string, number>();
  private readonly deleteIndex = new Map<string, number[]>();
  private deleteIndexBuilt = false;
  private readonly sortedLowers: string[] = [];

  private readonly hotwordMap = new Map<string, HotwordEntry>();
  private readonly hotwordDeleteIndex = new Map<string, string[]>();
  private readonly hotwordPrefixSet = new Set<string>();

  constructor(englishLexicon: LexiconData['english']) {
    let id = 0;
    for (const [rawKey, value] of Object.entries(englishLexicon)) {
      const lower = rawKey.toLowerCase();
      if (!lower || !Array.isArray(value) || value.length < 2) continue;
      const [word, freq] = value;
      this.entries.push({ lower, word, freq });
      this.exactMap.set(lower, id);
      // Only include SUBTLEX + curated words (freq >= 1.5) in prefix-hold index so ultra-rare
      // SCOWL tail words (freq = 1.4, e.g. "rugose", "minatory") stay O(1) exact-match without
      // ever hijacking mid-word Chinese Xiaohe prefixes like "rugo" (如果).
      if (freq >= 1.5) {
        this.sortedLowers.push(lower);
      }

      id++;
    }

    this.sortedLowers.sort();
  }

  /**
   * Lazily build tiered SymSpell delete index on first typo-correction query so cold startup
   * stays under ~60ms on Chrome content scripts and Android QuickJS.
   */
  private ensureDeleteIndex(): void {
    if (this.deleteIndexBuilt) return;
    this.deleteIndexBuilt = true;
    for (let id = 0; id < this.entries.length; id++) {
      const { lower, freq } = this.entries[id];
      // Tiered SymSpell indexing:
      // - Top common & curated modern/tech words (freq >= 7.2) get full edit-distance-2 typo correction.
      // - Mid-frequency words (3.8 <= freq < 7.2) get fast edit-distance-1 typo correction.
      // - Tail specialized words (freq < 3.8) stay exact/prefix-only so typos never jump to obscure words.
      const maxDel =
        freq >= 7.2 ? (lower.length <= 3 ? 1 : 2) : freq >= 3.8 ? 1 : 0;
      if (maxDel > 0) {
        const deletes = generateDeletes(lower, maxDel);
        for (const del of deletes) {
          let bucket = this.deleteIndex.get(del);
          if (!bucket) {
            bucket = [];
            this.deleteIndex.set(del, bucket);
          }
          bucket.push(id);
        }
      }
    }
  }

  hasBaseWord(word: string): boolean {
    const lower = word.toLowerCase();
    return Boolean(lower && this.exactMap.has(lower));
  }

  lookupExact(word: string): SpellCandidate | null {
    const lower = word.toLowerCase();
    if (!lower) return null;

    const hw = this.hotwordMap.get(lower);
    if (hw) {
      const baseId = this.exactMap.get(lower);
      const baseEntry = baseId !== undefined ? this.entries[baseId] : undefined;
      const baseFreq = baseEntry ? baseEntry.freq : 0;
      const baseWord = hw.baseWord ?? baseEntry?.word;
      return {
        word: hw.word,
        lower: hw.lower,
        distance: 0,
        freq: hw.freq,
        baseFreq,
        ...(baseWord !== undefined ? { baseWord } : {}),
        score: hw.freq,
        isHotword: true,
        isCustomHotword: hw.isCustomHotword,
      };
    }

    const id = this.exactMap.get(lower);
    if (id !== undefined) {
      const entry = this.entries[id];
      return {
        word: entry.word,
        lower: entry.lower,
        distance: 0,
        freq: entry.freq,
        baseFreq: entry.freq,
        baseWord: entry.word,
        score: entry.freq,
        isHotword: false,
      };
    }

    return null;
  }

  isValidPrefix(prefix: string): boolean {
    const lower = prefix.toLowerCase();
    if (!lower) return false;
    if (this.hotwordPrefixSet.has(lower)) return true;

    const arr = this.sortedLowers;
    let lo = 0;
    let hi = arr.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (arr[mid] < lower) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo < arr.length && arr[lo].startsWith(lower);
  }

  addHotwords(enMap: Record<string, string>, isCustom = false): void {
    for (const [rawKey, canonical] of Object.entries(enMap)) {
      const lower = rawKey.trim().toLowerCase();
      const word = canonical.trim();
      if (!lower || !word || lower.length < 2) continue;

      const baseId = this.exactMap.get(lower);
      const baseEntry = baseId !== undefined ? this.entries[baseId] : undefined;
      const baseFreq = baseEntry ? baseEntry.freq : 0;
      const baseWord = baseEntry?.word;
      const freq = Math.max(baseFreq, HOTWORD_BASE_FREQ) + HOTWORD_BOOST;

      const existing = this.hotwordMap.get(lower);
      const alreadyIndexed = existing !== undefined;
      if (!existing || isCustom || !existing.isCustomHotword) {
        this.hotwordMap.set(lower, {
          lower,
          word,
          freq,
          ...(baseWord !== undefined ? { baseWord } : {}),
          isCustomHotword: isCustom || Boolean(existing?.isCustomHotword),
        });
      }

      if (!alreadyIndexed) {
        for (let k = 1; k <= lower.length; k++) {
          this.hotwordPrefixSet.add(lower.slice(0, k));
        }
        const maxDel = lower.length <= 3 ? 1 : 2;
        for (const del of generateDeletes(lower, maxDel)) {
          let bucket = this.hotwordDeleteIndex.get(del);
          if (!bucket) {
            bucket = [];
            this.hotwordDeleteIndex.set(del, bucket);
          }
          bucket.push(lower);
        }
      }
    }
  }

  setHotwords(enMap: Record<string, string>, customEnMap?: Record<string, string>): void {
    this.hotwordMap.clear();
    this.hotwordDeleteIndex.clear();
    this.hotwordPrefixSet.clear();
    this.addHotwords(enMap, false);
    if (customEnMap) {
      this.addHotwords(customEnMap, true);
    }
  }

  suggest(word: string, maxEditDistance = 2, options?: SpellSuggestOptions): SpellCandidate[] {
    const lower = word.toLowerCase();
    if (!lower || lower.length < 2) return [];
    const touchMode = Boolean(options?.touchMode);

    const effectiveMax = lower.length <= 2
      ? Math.min(1, Math.max(0, maxEditDistance))
      : Math.min(2, Math.max(0, maxEditDistance));

    const resultsByLower = new Map<string, SpellCandidate>();
    const exact = this.lookupExact(lower);
    if (exact) {
      resultsByLower.set(lower, exact);
    }

    if (effectiveMax > 0) {
      const visitedIds = new Set<number>();
      const queryDeletes = [lower, ...generateDeletes(lower, effectiveMax)];

      const considerCandidate = (
        entry: LexiconWordEntry | HotwordEntry,
        isHotword: boolean
      ): void => {
        const existing = resultsByLower.get(entry.lower);
        if (existing && (existing.isHotword || !isHotword)) return;

        const dist = osaDistance(lower, entry.lower, effectiveMax);
        if (dist > effectiveMax) return;

        const baseId = this.exactMap.get(entry.lower);
        const baseEntry = baseId !== undefined ? this.entries[baseId] : undefined;
        const baseFreq = baseEntry ? baseEntry.freq : 0;
        const baseWord =
          (isHotword && 'baseWord' in entry ? entry.baseWord : undefined) ?? baseEntry?.word;
        const isCustomHotword =
          isHotword && 'isCustomHotword' in entry ? entry.isCustomHotword : undefined;
        let qwertyBonus = 0;
        if (touchMode && dist > 0) {
          const sub = sameLengthSubstitutionDistance(lower, entry.lower);
          if (sub) {
            if (sub.count === 1 && sub.maxDist <= 1.25) qwertyBonus = 2.6;
            else if (sub.count === 1 && sub.maxDist <= 1.55) qwertyBonus = 1.6;
            else if (sub.count === 2 && sub.maxDist <= 1.45) qwertyBonus = 2.0;
          }
        }
        const editWeight = touchMode ? 5.2 : EDIT_DISTANCE_WEIGHT;
        resultsByLower.set(entry.lower, {
          word: entry.word,
          lower: entry.lower,
          distance: dist,
          freq: entry.freq,
          baseFreq,
          ...(baseWord !== undefined ? { baseWord } : {}),
          score: entry.freq - dist * editWeight + qwertyBonus,
          isHotword,
          ...(isCustomHotword !== undefined ? { isCustomHotword } : {}),
        });
      };

      for (const del of queryDeletes) {
        // 1. Check dynamic hotword index first
        const hwExact = this.hotwordMap.get(del);
        if (hwExact) {
          considerCandidate(hwExact, true);
        }
        const hwBucket = this.hotwordDeleteIndex.get(del);
        if (hwBucket) {
          for (const hwLower of hwBucket) {
            const hw = this.hotwordMap.get(hwLower);
            if (hw) considerCandidate(hw, true);
          }
        }

        // 2. Check exact match of delete string in base lexicon (handles missing char typos like "prosemiror")
        const baseExactDelId = this.exactMap.get(del);
        if (baseExactDelId !== undefined && !visitedIds.has(baseExactDelId)) {
          visitedIds.add(baseExactDelId);
          const entry = this.entries[baseExactDelId];
          const hw = this.hotwordMap.get(entry.lower);
          considerCandidate(hw ?? entry, Boolean(hw));
        }

        // 3. Check delete bucket in base lexicon (lazily indexed on first typo query)
        this.ensureDeleteIndex();
        const bucket = this.deleteIndex.get(del);
        if (bucket) {
          for (const id of bucket) {
            if (visitedIds.has(id)) continue;
            visitedIds.add(id);
            const entry = this.entries[id];
            const hw = this.hotwordMap.get(entry.lower);
            considerCandidate(hw ?? entry, Boolean(hw));
          }
        }
      }
    }

    const candidates = Array.from(resultsByLower.values());
    if (touchMode) {
      candidates.sort((a, b) => {
        if (a.distance === 0 && b.distance > 0) return -1;
        if (b.distance === 0 && a.distance > 0) return 1;
        if (b.score !== a.score) return b.score - a.score;
        if (a.distance !== b.distance) return a.distance - b.distance;
        return b.freq - a.freq;
      });
    } else {
      candidates.sort((a, b) => {
        if (a.distance !== b.distance) return a.distance - b.distance;
        return b.freq - a.freq;
      });
    }

    return candidates.slice(0, 10);
  }
}

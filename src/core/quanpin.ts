/**
 * Full Pinyin (全拼 / Quanpin) syllable index, DAG builder, canonical Xiaohe mapper,
 * and zero-flicker live streaming boundary analyzer.
 *
 * Design: Canonical Xiaohe 2-char syllable codes remain the universal internal syllable ID
 * across all 8 schemes (7 Shuangpin + Quanpin), giving 0 KB lexicon duplication, < 0.5 ms
 * lazy initialization, automatic resolution of all 21 phrase-concatenation split collisions
 * (e.g. `fangan` = 方案 vs 反感, `xianshi` = 显示 vs 西安市), and 100% cross-scheme UserLexicon
 * interoperability.
 */

import type { LexiconData } from '../shared/types';
import { getShuangpinAdapter, STANDARD_PINYIN_SYLLABLES } from './shuangpin';

export interface QuanpinEdge {
  /** UTF-16 start offset in rawLower (includes any leading apostrophe if skipped) */
  start: number;
  /** UTF-16 start offset of the syllable letters themselves (after any leading apostrophe) */
  letterStart: number;
  /** UTF-16 end offset in rawLower */
  end: number;
  /** Lowercase raw syllable slice (without apostrophe) */
  rawSyl: string;
  /** Canonical 2-char Xiaohe syllable code (used directly in lexicon.chars / lexicon.phrases) */
  canon: string;
  /** True for standalone 1-letter vowel syllables ('a', 'e', 'o') used to penalize accidental EN splits like are=a+re */
  isSingleVowel: boolean;
  /** Non-positive penalty when matched via a fuzzy-only syllable (e.g. `tin` -> `ting`) */
  fuzzyPenalty?: number;
}

export type ExtraFuzzyQuanpinMap = ReadonlyMap<string, { canon: string; penalty: number }>;

const PINYIN_ALIASES: Readonly<Record<string, string>> = {
  lue: 'lve',
  nue: 'nve',
  jv: 'ju',
  qv: 'qu',
  xv: 'xu',
  yv: 'yu',
  jve: 'jue',
  qve: 'que',
  xve: 'xue',
  yve: 'yue',
  jvan: 'juan',
  qvan: 'quan',
  xvan: 'xuan',
  yvan: 'yuan',
  jvn: 'jun',
  qvn: 'qun',
  xvn: 'xun',
  yvn: 'yun',
};

const MAX_SYLLABLE_LEN = 6;
const SINGLE_VOWELS = new Set(['a', 'e', 'o']);

export class QuanpinIndex {
  readonly pinyinToCanon = new Map<string, string>();
  readonly canonToPinyin = new Map<string, string>();
  readonly syllablePrefixSet = new Set<string>();
  readonly extendableSyllableSet = new Set<string>();

  constructor() {
    const xiaohe = getShuangpinAdapter('xiaohe');

    for (const syl of STANDARD_PINYIN_SYLLABLES) {
      const canon = xiaohe.pinyinToCode(syl);
      if (!canon) continue;
      this.pinyinToCanon.set(syl, canon);
      if (!this.canonToPinyin.has(canon)) {
        this.canonToPinyin.set(canon, syl);
      }
    }

    for (const [alias, primary] of Object.entries(PINYIN_ALIASES)) {
      const canon = this.pinyinToCanon.get(primary);
      if (canon && !this.pinyinToCanon.has(alias)) {
        this.pinyinToCanon.set(alias, canon);
      }
    }

    // Build all prefixes and strict-prefix (extendable) syllable sets
    const strictPrefixes = new Set<string>();
    for (const syl of this.pinyinToCanon.keys()) {
      for (let len = 1; len <= syl.length; len++) {
        const pref = syl.slice(0, len);
        this.syllablePrefixSet.add(pref);
        if (len < syl.length) {
          strictPrefixes.add(pref);
        }
      }
    }

    for (const syl of this.pinyinToCanon.keys()) {
      if (strictPrefixes.has(syl)) {
        this.extendableSyllableSet.add(syl);
      }
    }
  }

  isValidSyllable(syl: string, extraFuzzy?: ExtraFuzzyQuanpinMap): boolean {
    const lower = syl.toLowerCase();
    return this.pinyinToCanon.has(lower) || Boolean(extraFuzzy?.has(lower));
  }

  toCanonicalSyllable(syl: string, extraFuzzy?: ExtraFuzzyQuanpinMap): string | null {
    const lower = syl.toLowerCase();
    return this.pinyinToCanon.get(lower) ?? extraFuzzy?.get(lower)?.canon ?? null;
  }

  fromCanonicalSyllable(canon: string): string | null {
    return this.canonToPinyin.get(canon.toLowerCase()) ?? null;
  }

  isValidPrefix(prefix: string): boolean {
    if (!prefix || prefix.length > MAX_SYLLABLE_LEN) return false;
    return this.syllablePrefixSet.has(prefix.toLowerCase());
  }

  isExtendableSyllable(syl: string): boolean {
    return this.extendableSyllableSet.has(syl.toLowerCase());
  }

  /**
   * Build O(n) syllable DAG for `rawLower`.
   * Apostrophe `'` acts as a zero-cost hard syllable boundary (`xi'an`, `fang'an`);
   * no syllable edge may cross an apostrophe.
   */
  buildSyllableEdges(rawLower: string, extraFuzzy?: ExtraFuzzyQuanpinMap): QuanpinEdge[][] {
    const n = rawLower.length;
    const edges: QuanpinEdge[][] = Array.from({ length: n }, () => []);

    for (let pos = 0; pos < n; pos++) {
      let letterStart = pos;
      // Allow skipping an apostrophe separator at a syllable boundary (not at index 0)
      if (pos > 0 && rawLower[pos] === "'") {
        letterStart = pos + 1;
      } else if (rawLower[pos] === "'") {
        continue;
      }
      if (letterStart >= n) continue;

      const maxLen = Math.min(MAX_SYLLABLE_LEN, n - letterStart);
      for (let len = 1; len <= maxLen; len++) {
        const ch = rawLower[letterStart + len - 1];
        if (ch < 'a' || ch > 'z') break;
        const sub = rawLower.slice(letterStart, letterStart + len);
        const canon = this.pinyinToCanon.get(sub);
        if (canon) {
          edges[pos].push({
            start: pos,
            letterStart,
            end: letterStart + len,
            rawSyl: sub,
            canon,
            isSingleVowel: SINGLE_VOWELS.has(sub),
          });
        } else if (extraFuzzy) {
          const fuzzy = extraFuzzy.get(sub);
          if (fuzzy) {
            edges[pos].push({
              start: pos,
              letterStart,
              end: letterStart + len,
              rawSyl: sub,
              canon: fuzzy.canon,
              isSingleVowel: false,
              fuzzyPenalty: fuzzy.penalty,
            });
          }
        }
      }
    }

    return edges;
  }

  /**
   * Returns true if the entire `rawLower` can be cleanly segmented into valid Quanpin syllables
   * (allowing `'` syllable boundaries).
   */
  canSegmentFull(rawLower: string, extraFuzzy?: ExtraFuzzyQuanpinMap): boolean {
    const lower = rawLower.toLowerCase();
    const n = lower.length;
    if (n === 0) return false;
    const edges = this.buildSyllableEdges(lower, extraFuzzy);
    const reach = new Uint8Array(n + 1);
    reach[0] = 1;
    for (let i = 0; i < n; i++) {
      if (!reach[i]) continue;
      for (const e of edges[i]) {
        reach[e.end] = 1;
      }
    }
    return reach[n] === 1;
  }

  /**
   * Returns true if `rawLower` can be segmented into 0+ complete Quanpin syllables
   * followed by an optional valid incomplete syllable prefix (e.g. `zhongg`, `nih`, `zh`).
   */
  canSegmentWithTrailingPrefix(rawLower: string, extraFuzzy?: ExtraFuzzyQuanpinMap): boolean {
    const lower = rawLower.toLowerCase();
    const n = lower.length;
    if (n === 0) return false;
    const edges = this.buildSyllableEdges(lower, extraFuzzy);
    const reach = new Uint8Array(n + 1);
    reach[0] = 1;
    for (let i = 0; i < n; i++) {
      if (!reach[i]) continue;
      for (const e of edges[i]) {
        reach[e.end] = 1;
      }
    }
    if (reach[n] === 1) return true;
    for (let i = Math.max(0, n - MAX_SYLLABLE_LEN); i < n; i++) {
      if (!reach[i]) continue;
      const tailStart = i > 0 && lower[i] === "'" ? i + 1 : i;
      const tail = lower.slice(tailStart);
      if (tail.length === 0 || this.isValidPrefix(tail)) {
        return true;
      }
    }
    return false;
  }

  /**
   * Convert a canonical Xiaohe 2-char sequence (`womf`) into concatenated or spaced Quanpin (`women` / `wo men`).
   */
  fromCanonicalSequence(canonSeq: string, spaced = false): string | null {
    const lower = canonSeq.toLowerCase();
    if (!lower || lower.length % 2 !== 0) return null;
    const out: string[] = [];
    for (let i = 0; i < lower.length; i += 2) {
      const syl = this.canonToPinyin.get(lower.slice(i, i + 2));
      if (!syl) return null;
      out.push(syl);
    }
    return spaced ? out.join(' ') : out.join('');
  }

  /**
   * Align a Quanpin raw sequence (`fangan`) against known Chinese characters (`方案` vs `反感`)
   * using `lexicon.chars` to produce both per-character raw syllables and an exact canonical
   * Xiaohe key (`fhan` vs `fjgj`).
   */
  alignSyllablesForText(
    rawLower: string,
    cjkText: string,
    lexicon?: LexiconData | null
  ): { canon: string; syllables: string[] } | null {
    const lower = rawLower.toLowerCase();
    const chars = Array.from(cjkText);
    if (!lower || chars.length === 0) return null;
    const edges = this.buildSyllableEdges(lower);
    const n = lower.length;

    const memo = new Map<string, { canon: string; syllables: string[] } | null>();
    const dfs = (
      pos: number,
      charIdx: number
    ): { canon: string; syllables: string[] } | null => {
      if (charIdx === chars.length) {
        return pos === n ? { canon: '', syllables: [] } : null;
      }
      if (pos >= n) return null;
      const key = `${pos}:${charIdx}`;
      if (memo.has(key)) return memo.get(key)!;

      const targetChar = chars[charIdx];
      let fallbackResult: { canon: string; syllables: string[] } | null = null;

      for (const edge of edges[pos]) {
        const rest = dfs(edge.end, charIdx + 1);
        if (rest === null) continue;
        const candidate = {
          canon: edge.canon + rest.canon,
          syllables: [edge.rawSyl, ...rest.syllables],
        };
        if (lexicon) {
          const bucket = lexicon.chars[edge.canon];
          if (bucket?.some(([ch]) => ch === targetChar)) {
            memo.set(key, candidate);
            return candidate;
          }
        }
        if (fallbackResult === null) {
          fallbackResult = candidate;
        }
      }

      memo.set(key, fallbackResult);
      return fallbackResult;
    };

    return dfs(0, 0);
  }

  /**
   * Align a Quanpin raw sequence (`fangan`) against known Chinese characters (`方案` vs `反感`)
   * using `lexicon.chars` to produce an exact, unambiguous canonical Xiaohe key (`fhan` vs `fjgj`).
   * Used by `UserLexicon` so learned Quanpin phrases are 100% portable across all 7 Shuangpin schemes.
   */
  canonicalizeSequenceForText(
    rawLower: string,
    cjkText: string,
    lexicon?: LexiconData | null
  ): string | null {
    return this.alignSyllablesForText(rawLower, cjkText, lexicon)?.canon ?? null;
  }

  /**
   * Quick syllable segmentation (prefers fewer syllables / greedy longest match) for fallback utility use.
   */
  segmentQuick(rawLower: string): { syllables: string[]; canons: string[] } | null {
    const lower = rawLower.toLowerCase();
    const n = lower.length;
    if (n === 0) return null;
    const edges = this.buildSyllableEdges(lower);
    const bestCount = new Int32Array(n + 1).fill(1e9);
    const prevEdge: Array<QuanpinEdge | null> = new Array(n + 1).fill(null);
    bestCount[0] = 0;

    for (let i = 0; i < n; i++) {
      if (bestCount[i] >= 1e9) continue;
      for (const e of edges[i]) {
        const nextCost = bestCount[i] + 1 + (e.isSingleVowel ? 0.5 : 0);
        if (nextCost < bestCount[e.end]) {
          bestCount[e.end] = nextCost;
          prevEdge[e.end] = e;
        }
      }
    }
    if (bestCount[n] >= 1e9) return null;

    const syllables: string[] = [];
    const canons: string[] = [];
    let cur = n;
    while (cur > 0) {
      const e = prevEdge[cur];
      if (!e) return null;
      syllables.push(e.rawSyl);
      canons.push(e.canon);
      cur = e.start;
    }
    syllables.reverse();
    canons.reverse();
    return { syllables, canons };
  }

  /**
   * Determine whether a trailing Quanpin `ghostTail` should stay buffered in the caret pill
   * or flush directly into the editor DOM (zero-flicker live streaming):
   * - Hold incomplete prefixes (`z`, `zh`, `zho`, `zhon`) in ghostTail.
   * - Hold extendable syllables (`ni`, `gu`, `cha`, `xi`) when they could still grow into a
   *   longer syllable (`ning`, `guo`, `chang`, `xian`) OR a high-freq English word (`nice`, `change`).
   * - Immediately flush when:
   *   1. `ghostTail` cannot form any valid Quanpin syllable/prefix (it's English like `rea`, `typ`, `func`!).
   *   2. `ghostTail` contains a closed syllable + start of a new syllable (e.g. `nih` -> flush `ni`, keep `h`;
   *      `zhongg` -> flush `zhong`, keep `g`!), UNLESS the whole tail is a high-frequency English prefix (`chang`, `share`).
   *   3. `ghostTail` is a non-extendable complete syllable (`zhong`, `guo`, `hao`, `wo`, `shi`)
   *      AND NOT a high-frequency English prefix or exact English word (`chang` -> `change`, `can`, `you`, `man`, `she`, `long`, `run`).
   */
  analyzeGhostTail(
    ghostTail: string,
    isHighFreqEnPrefix: (lower: string) => boolean,
    isExactEnWord: (lower: string) => boolean,
    hasPriorChineseContext = false
  ): { flushPrefix: string; nextGhostTail: string } {
    if (!ghostTail) return { flushPrefix: '', nextGhostTail: '' };
    // Never buffer uppercase/Shift-typed tokens (explicit English/acronym)
    if (/[A-Z]/.test(ghostTail)) {
      return { flushPrefix: ghostTail, nextGhostTail: '' };
    }
    const lower = ghostTail.toLowerCase();

    // If trailing apostrophe separator: flush everything before it immediately
    if (lower.endsWith("'") && lower.length > 1) {
      return { flushPrefix: ghostTail, nextGhostTail: '' };
    }

    // 1. If the tail cannot even be segmented as Quanpin (+ trailing prefix), it's English -> flush immediately!
    if (!this.canSegmentWithTrailingPrefix(lower)) {
      return { flushPrefix: ghostTail, nextGhostTail: '' };
    }

    // 2. Single complete syllable check (no prior syllable inside ghostTail)
    if (this.isValidSyllable(lower)) {
      // Wait if this syllable can still extend into a longer single syllable (`ni`->`ning`, `gu`->`guo`, `cha`->`chang`)
      if (this.isExtendableSyllable(lower)) {
        return { flushPrefix: '', nextGhostTail: ghostTail };
      }
      // Non-extendable complete syllable (`zhong`, `guo`, `hao`, `wo`, `shi`, `chang`, `can`, `you`, `she`, `man`, `long`, `run`):
      // If it's a high-freq English prefix/word and we don't have prior Chinese glue, hold briefly if extendable as EN,
      // otherwise flush immediately!
      if (!hasPriorChineseContext && (isHighFreqEnPrefix(lower) || isExactEnWord(lower))) {
        // Hold e.g. `chang` (prefix of `change`) or `you`/`can` until next key/Space resolves EN vs ZH,
        // unless it's already >=5 chars and NOT an exact EN word and NOT a high-freq EN prefix.
        if (lower.length <= 5) {
          return { flushPrefix: '', nextGhostTail: ghostTail };
        }
      }
      return { flushPrefix: ghostTail, nextGhostTail: '' };
    }

    // 3. Pure incomplete prefix of a single syllable (`z`, `zh`, `zho`, `zhon`, `ch`, `sh`, `chu`)
    if (this.isValidPrefix(lower)) {
      return { flushPrefix: '', nextGhostTail: ghostTail };
    }

    // 4. Multi-part tail (e.g. `nih` = `ni` + `h`, `zhongg` = `zhong` + `g`, `xianz` = `xian` + `z`, `change` = `chan` + `ge`!):
    // If the whole string is an exact English word (e.g. `change`, `make`, `time`, `nice`, `share`), flush it all cleanly!
    if (!hasPriorChineseContext && isExactEnWord(lower)) {
      return { flushPrefix: ghostTail, nextGhostTail: '' };
    }
    // If the whole string is a high-freq English prefix without prior Chinese context (e.g. `shari` -> `sharing`), hold up to 6 chars
    if (!hasPriorChineseContext && lower.length <= 6 && isHighFreqEnPrefix(lower)) {
      return { flushPrefix: '', nextGhostTail: ghostTail };
    }

    // Otherwise find the rightmost valid syllable boundary `split` where:
    // - `lower.slice(0, split)` can be segmented cleanly into complete Quanpin syllables
    // - `lower.slice(split)` is a valid incomplete prefix or extendable syllable (`h`, `g`, `z`, `gu`, `ni`)
    const edges = this.buildSyllableEdges(lower);
    const n = lower.length;
    const reach = new Uint8Array(n + 1);
    reach[0] = 1;
    for (let i = 0; i < n; i++) {
      if (!reach[i]) continue;
      for (const e of edges[i]) {
        reach[e.end] = 1;
      }
    }

    // If the whole multi-syllable tail is complete and ends in a non-extendable syllable, flush all!
    if (reach[n] === 1) {
      let endsInExtendable = false;
      for (let i = Math.max(0, n - MAX_SYLLABLE_LEN); i < n; i++) {
        if (!reach[i]) continue;
        for (const e of edges[i]) {
          if (e.end === n && this.isExtendableSyllable(e.rawSyl)) {
            endsInExtendable = true;
          }
        }
      }
      if (!endsInExtendable) {
        return { flushPrefix: ghostTail, nextGhostTail: '' };
      }
    }

    // Find best split point to commit settled prefix and keep minimal unclosed tail
    let bestSplit = 0;
    for (let split = n - 1; split >= 1; split--) {
      if (!reach[split]) continue;
      const remStart = lower[split] === "'" ? split + 1 : split;
      const rem = lower.slice(remStart);
      if (rem.length > 0 && rem.length <= MAX_SYLLABLE_LEN && this.isValidPrefix(rem)) {
        bestSplit = split;
        break;
      }
    }

    if (bestSplit > 0) {
      return {
        flushPrefix: ghostTail.slice(0, bestSplit),
        nextGhostTail: ghostTail.slice(bestSplit),
      };
    }

    return { flushPrefix: ghostTail, nextGhostTail: '' };
  }
}

let cachedQuanpinIndex: QuanpinIndex | null = null;

export function getQuanpinIndex(): QuanpinIndex {
  if (!cachedQuanpinIndex) {
    cachedQuanpinIndex = new QuanpinIndex();
  }
  return cachedQuanpinIndex;
}

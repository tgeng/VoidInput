/**
 * Xiaohe Shuangpin (小鹤双拼) keymap, validator, and Pinyin <-> Xiaohe converter.
 * Preserves full backwards-compatible exports while delegating to the unified
 * multi-scheme engine in `./shuangpin`.
 */

import { getShuangpinAdapter, SHUANGPIN_SCHEMES } from './shuangpin';

const XIAOHE_SPEC = SHUANGPIN_SCHEMES.xiaohe;
const XIAOHE_ADAPTER = getShuangpinAdapter('xiaohe');

export const XIAOHE_INITIAL_TO_PINYIN: Record<string, string> = { ...XIAOHE_SPEC.initialMap };

export const XIAOHE_FINAL_TO_PINYIN: Record<string, string[]> = { ...XIAOHE_SPEC.finalMap };

export const XIAOHE_ZERO_INITIAL_TO_PINYIN: Record<string, string> = {
  ...XIAOHE_SPEC.zeroInitialMap,
  aj: 'an',
};

/** Optional zero-initial keystroke aliases mapped to their canonical 2-key Xiaohe code. */
export const XIAOHE_ZERO_INITIAL_ALIASES: Record<string, string> = {
  ...XIAOHE_SPEC.zeroInitialAliases,
};

/** Precomputed map from valid 2-key Xiaohe code -> possible toneless Pinyin syllables */
export const XIAOHE_TO_PINYIN_MAP: Record<string, string[]> = {
  ...XIAOHE_ADAPTER.codeToPinyin,
};

export const VALID_XIAOHE_CODES: Set<string> = new Set(XIAOHE_ADAPTER.validCodes);

/** Check whether a 2-letter lowercase string is a valid Xiaohe Shuangpin syllable. */
export function isValidXiaoheCode(code: string): boolean {
  return XIAOHE_ADAPTER.isValidPair(code);
}

/** Canonicalize a 2-letter lowercase Xiaohe syllable alias (e.g. "aj" -> "an"). */
export function canonicalizeXiaoheCode(code: string): string {
  return XIAOHE_ADAPTER.canonicalizePair(code);
}

/**
 * Canonicalize 2-key aligned zero-initial aliases inside a lowercase Xiaohe sequence
 * (e.g. "ajqr" -> "anqr", "fhaj" -> "fhan"), leaving any trailing odd key untouched.
 */
export function canonicalizeXiaoheSequence(seq: string): string {
  return XIAOHE_ADAPTER.canonicalizeSequence(seq);
}

/**
 * Convert a single toneless Pinyin syllable (e.g. "shuang", "lv", "ang", "ju")
 * into its 2-letter Xiaohe Shuangpin key code (e.g. "ul", "lv", "ah", "ju").
 * Returns null if the syllable is invalid.
 */
export function pinyinSyllableToXiaohe(rawSyllable: string): string | null {
  return XIAOHE_ADAPTER.pinyinToCode(rawSyllable);
}

/** Convert an array of Pinyin syllables into a concatenated Xiaohe string. */
export function pinyinListToXiaohe(syllables: string[]): string | null {
  return XIAOHE_ADAPTER.pinyinListToCode(syllables);
}

/**
 * Returns true if an entire lowercase ASCII string can be cleanly partitioned
 * into valid 2-key Xiaohe Shuangpin syllables (must have even length).
 */
export function isCompleteXiaoheSequence(seq: string): boolean {
  return XIAOHE_ADAPTER.isCompleteSequence(seq);
}

/**
 * Fast deterministic English-only check: returns true if the string contains
 * at least one 2-key aligned block that is phonologically ILLEGAL in Xiaohe
 * (e.g. "in", "it", "st", "be", "on", "at", "ex", "ap").
 */
export function hasIllegalXiaohePair(seq: string): boolean {
  return XIAOHE_ADAPTER.hasIllegalPair(seq);
}

/**
 * Expand a single surviving Xiaohe key `ch` into all canonical 2-key Xiaohe
 * syllable codes where either the initial (`[ch, *]`) or final (`[*, ch]`)
 * was dropped, deduplicated in canonical form (e.g. `aj` -> `an`).
 */
export function expandSingleXiaoheKey(ch: string): string[] {
  return XIAOHE_ADAPTER.expandSingleKey(ch);
}

/**
 * Find all syllable indices `k in [0 .. (seq.length + 1) / 2 - 1]` where
 * deleting one key inside syllable `k` explains odd-length sequence `seq`:
 * - prefix `seq.slice(0, 2 * k)` is empty or a complete Xiaohe sequence
 * - suffix `seq.slice(2 * k + 1)` is empty or a complete Xiaohe sequence
 * - surviving single key `seq[2 * k]` expands to >= 1 valid Xiaohe code.
 */
export function findValidOneDropPositions(seq: string): number[] {
  return XIAOHE_ADAPTER.findValidOneDropPositions(seq);
}

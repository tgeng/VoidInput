/**
 * Configurable Chinese Fuzzy Pinyin (模糊音) engine shared across all 7 Shuangpin schemes
 * and Quanpin (Full Pinyin), operating on canonical Xiaohe 2-char syllable codes so the
 * lexicon remains single-copy with zero overhead when disabled.
 */

import {
  getShuangpinAdapter,
  SHUANGPIN_SCHEMES,
  STANDARD_PINYIN_SYLLABLES,
  type ShuangpinSchemeId,
  type ShuangpinSchemeSpec,
} from './shuangpin';

export type FuzzyPinyinRuleId =
  | 'z_zh'
  | 'c_ch'
  | 's_sh'
  | 'l_n'
  | 'f_h'
  | 'r_l'
  | 'an_ang'
  | 'en_eng'
  | 'in_ing'
  | 'ian_iang'
  | 'uan_uang';

export interface FuzzyPinyinRuleSpec {
  id: FuzzyPinyinRuleId;
  group: 'initial' | 'final';
  a: string;
  b: string;
  label: string;
  example: string;
}

export const FUZZY_PINYIN_RULES: readonly FuzzyPinyinRuleSpec[] = [
  { id: 'z_zh', group: 'initial', a: 'z', b: 'zh', label: 'z ↔ zh', example: '在/摘 · 知/资' },
  { id: 'c_ch', group: 'initial', a: 'c', b: 'ch', label: 'c ↔ ch', example: '才/柴 · 吃/次' },
  { id: 's_sh', group: 'initial', a: 's', b: 'sh', label: 's ↔ sh', example: '四/十 · 是/思' },
  { id: 'l_n', group: 'initial', a: 'l', b: 'n', label: 'l ↔ n', example: '蓝/男 · 你/里' },
  { id: 'f_h', group: 'initial', a: 'f', b: 'h', label: 'f ↔ h', example: '发/哈 · 湖/福' },
  { id: 'r_l', group: 'initial', a: 'r', b: 'l', label: 'r ↔ l', example: '热/乐 · 人/伦' },
  { id: 'an_ang', group: 'final', a: 'an', b: 'ang', label: 'an ↔ ang', example: '安/昂 · 难/囊' },
  { id: 'en_eng', group: 'final', a: 'en', b: 'eng', label: 'en ↔ eng', example: '真/争 · 等/扽' },
  { id: 'in_ing', group: 'final', a: 'in', b: 'ing', label: 'in ↔ ing', example: '今/京 · 明/民' },
  { id: 'ian_iang', group: 'final', a: 'ian', b: 'iang', label: 'ian ↔ iang', example: '见/江 · 联/亮' },
  { id: 'uan_uang', group: 'final', a: 'uan', b: 'uang', label: 'uan ↔ uang', example: '关/光 · 专/装' },
];

const VALID_RULE_IDS = new Set<string>(FUZZY_PINYIN_RULES.map((r) => r.id));

/** Normalize & deduplicate an untrusted array of fuzzy pinyin rule IDs. */
export function normalizeFuzzyPinyinRules(raw: unknown): FuzzyPinyinRuleId[] {
  if (!Array.isArray(raw)) return [];
  const seen = new Set<FuzzyPinyinRuleId>();
  const out: FuzzyPinyinRuleId[] = [];
  for (const item of raw) {
    if (typeof item === 'string' && VALID_RULE_IDS.has(item)) {
      const id = item as FuzzyPinyinRuleId;
      if (!seen.has(id)) {
        seen.add(id);
        out.push(id);
      }
    }
  }
  return out;
}

export interface FuzzyCanonVariant {
  canon: string;
  /** Non-positive log-frequency penalty (0 for exact match, -0.85 for 1 rule, -1.6 for 2 rules) */
  penalty: number;
}

const ONE_RULE_PENALTY = -0.85;
const TWO_RULE_PENALTY = -1.6;
const MAX_FUZZY_PHRASE_VARIANTS = 16;

function splitMandarinSyllable(syl: string): [string, string] {
  if (syl.startsWith('zh') || syl.startsWith('ch') || syl.startsWith('sh')) {
    return [syl.slice(0, 2), syl.slice(2)];
  }
  const ch = syl[0];
  if (ch === 'a' || ch === 'e' || ch === 'o') {
    return ['', syl];
  }
  return [ch, syl.slice(1)];
}

/**
 * Encode ANY Mandarin-shaped syllable (including fuzzy-only syllables like `tin`, `din`, `ten`,
 * `len`, `ho`, `biang`, `duang`) into 2-char Shuangpin key code(s) for a given scheme spec.
 */
function encodeAnySyllableForScheme(
  initial: string,
  final: string,
  spec: ShuangpinSchemeSpec
): string[] {
  if (!initial) {
    const out: string[] = [];
    for (const [code, syl] of Object.entries(spec.zeroInitialMap)) {
      if (syl === final) out.push(code);
    }
    for (const [alias, primary] of Object.entries(spec.zeroInitialAliases)) {
      if (spec.zeroInitialMap[primary] === final) out.push(alias);
    }
    return out;
  }

  let initKey: string | null = null;
  for (const [k, v] of Object.entries(spec.initialMap)) {
    if (v === initial) {
      initKey = k;
      break;
    }
  }
  if (!initKey) return [];

  let finalKey: string | null = null;
  for (const [k, finals] of Object.entries(spec.finalMap)) {
    if (finals.includes(final)) {
      finalKey = k;
      break;
    }
  }
  if (!finalKey) return [];

  return [initKey + finalKey];
}

/**
 * Precomputed O(1) Fuzzy Pinyin index for a specific `(schemeId, activeRules)` pair.
 * When `activeRules` is empty (`isEmpty === true`), all callers fast-path with zero overhead.
 */
export class FuzzyPinyinIndex {
  readonly schemeId: ShuangpinSchemeId;
  readonly rules: readonly FuzzyPinyinRuleId[];
  readonly isEmpty: boolean;

  /** Scheme raw 2-key pair (including fuzzy-only pairs like Xiaohe `tb`=`tin`) -> canonical Xiaohe variants */
  private readonly rawPairToCanons = new Map<string, FuzzyCanonVariant[]>();
  /** Canonical Xiaohe 2-key pair -> exact + fuzzy canonical Xiaohe variants */
  private readonly canonPairToVariants = new Map<string, FuzzyCanonVariant[]>();
  /** Full Pinyin syllable (including fuzzy-only like `tin`, `din`, `ten`, `len`) -> primary canonical code + fuzzy penalty */
  private readonly fuzzyOnlyQuanpinMap = new Map<string, { canon: string; penalty: number }>();

  constructor(schemeId: ShuangpinSchemeId, rules: readonly FuzzyPinyinRuleId[]) {
    this.schemeId = schemeId;
    this.rules = rules;
    this.isEmpty = rules.length === 0;
    if (this.isEmpty) return;

    const ruleSet = new Set<FuzzyPinyinRuleId>(rules);
    const activeInitialPairs = FUZZY_PINYIN_RULES.filter(
      (r) => r.group === 'initial' && ruleSet.has(r.id)
    );
    const activeFinalPairs = FUZZY_PINYIN_RULES.filter(
      (r) => r.group === 'final' && ruleSet.has(r.id)
    );

    const xiaohe = getShuangpinAdapter('xiaohe');
    const schemeSpec = SHUANGPIN_SCHEMES[schemeId];
    const schemeAdapter = getShuangpinAdapter(schemeId);

    // Helper: get initial swaps (including self with cost 0)
    const expandInitial = (init: string): Array<{ val: string; cost: number }> => {
      const seen = new Map<string, number>([[init, 0]]);
      for (const rule of activeInitialPairs) {
        if (init === rule.a && !seen.has(rule.b)) seen.set(rule.b, 1);
        else if (init === rule.b && !seen.has(rule.a)) seen.set(rule.a, 1);
      }
      return Array.from(seen.entries()).map(([val, cost]) => ({ val, cost }));
    };

    // Helper: get final swaps (including self with cost 0)
    const expandFinal = (fin: string): Array<{ val: string; cost: number }> => {
      const seen = new Map<string, number>([[fin, 0]]);
      for (const rule of activeFinalPairs) {
        if (fin === rule.a && !seen.has(rule.b)) seen.set(rule.b, 1);
        else if (fin === rule.b && !seen.has(rule.a)) seen.set(rule.a, 1);
      }
      return Array.from(seen.entries()).map(([val, cost]) => ({ val, cost }));
    };

    const addVariant = (
      map: Map<string, Map<string, number>>,
      key: string,
      canon: string,
      penalty: number
    ) => {
      let bucket = map.get(key);
      if (!bucket) {
        bucket = new Map<string, number>();
        map.set(key, bucket);
      }
      const prev = bucket.get(canon);
      if (prev === undefined || penalty > prev) {
        bucket.set(canon, penalty);
      }
    };

    const rawBuilder = new Map<string, Map<string, number>>();
    const canonBuilder = new Map<string, Map<string, number>>();

    // Walk every valid standard Mandarin syllable `s` and map every fuzzy-typed spelling `fSyl`
    // that could refer to `s` -> `canon(s)`.
    for (const stdSyl of STANDARD_PINYIN_SYLLABLES) {
      const targetCanon = xiaohe.pinyinToCode(stdSyl);
      if (!targetCanon) continue;
      const [stdInit, stdFin] = splitMandarinSyllable(stdSyl);
      const initExps = expandInitial(stdInit);
      const finExps = expandFinal(stdFin);

      for (const ie of initExps) {
        for (const fe of finExps) {
          const totalCost = ie.cost + fe.cost;
          const penalty =
            totalCost === 0 ? 0 : totalCost === 1 ? ONE_RULE_PENALTY : TWO_RULE_PENALTY;
          const typedSyl = ie.val + fe.val;

          // 1. Canonical Xiaohe -> Canonical Xiaohe variants (when typedSyl is standard Pinyin)
          const typedCanon = xiaohe.pinyinToCode(typedSyl);
          if (typedCanon) {
            addVariant(canonBuilder, typedCanon, targetCanon, penalty);
          } else if (totalCost > 0) {
            // Fuzzy-only Quanpin syllable (e.g. `tin` -> `tk`, `din` -> `dk`, `ten` -> `tg`, `len` -> `lg`)
            const prev = this.fuzzyOnlyQuanpinMap.get(typedSyl);
            if (!prev || penalty > prev.penalty) {
              this.fuzzyOnlyQuanpinMap.set(typedSyl, { canon: targetCanon, penalty });
            }
          }

          // 2. Scheme raw 2-key pair -> Canonical Xiaohe variants (handles BOTH valid and fuzzy-only pairs!)
          const rawCodes = encodeAnySyllableForScheme(ie.val, fe.val, schemeSpec);
          for (const rawCode of rawCodes) {
            addVariant(rawBuilder, rawCode, targetCanon, penalty);
          }
          // Also handle scheme-specific standard aliases if typedSyl is standard
          if (typedCanon) {
            const stdSchemeCode = schemeAdapter.pinyinToCode(typedSyl);
            if (stdSchemeCode) {
              addVariant(rawBuilder, stdSchemeCode, targetCanon, penalty);
            }
          }
        }
      }
    }

    const finalize = (
      src: Map<string, Map<string, number>>,
      dst: Map<string, FuzzyCanonVariant[]>
    ) => {
      for (const [k, bucket] of src.entries()) {
        const list = Array.from(bucket.entries())
          .map(([canon, penalty]) => ({ canon, penalty }))
          .sort((a, b) => b.penalty - a.penalty || a.canon.localeCompare(b.canon));
        dst.set(k, list);
      }
    };

    finalize(rawBuilder, this.rawPairToCanons);
    finalize(canonBuilder, this.canonPairToVariants);
  }

  /** True if `rawPair` (2-char lowercase in active Shuangpin scheme) maps to >= 1 fuzzy canonical syllable. */
  isValidFuzzyRawPair(rawPair: string): boolean {
    if (this.isEmpty || rawPair.length !== 2) return false;
    return this.rawPairToCanons.has(rawPair);
  }

  /** Expand a 2-char scheme raw pair into exact + fuzzy canonical Xiaohe codes (descending by penalty). */
  expandRawPairToCanons(rawPair: string): FuzzyCanonVariant[] {
    if (this.isEmpty || rawPair.length !== 2) return [];
    return this.rawPairToCanons.get(rawPair) ?? [];
  }

  /** Expand a 2-char canonical Xiaohe code into exact + fuzzy canonical Xiaohe codes. */
  expandCanonPair(canonPair: string): FuzzyCanonVariant[] {
    if (this.isEmpty || canonPair.length !== 2) {
      return canonPair.length === 2 ? [{ canon: canonPair, penalty: 0 }] : [];
    }
    return this.canonPairToVariants.get(canonPair) ?? [{ canon: canonPair, penalty: 0 }];
  }

  /** Expand an even-length scheme raw sequence (2..8 chars) into bounded canonical Xiaohe phrase keys. */
  expandRawSequenceToCanons(
    rawSeq: string,
    maxVariants = MAX_FUZZY_PHRASE_VARIANTS
  ): FuzzyCanonVariant[] {
    if (this.isEmpty || rawSeq.length < 2 || rawSeq.length % 2 !== 0) return [];
    const sylCount = rawSeq.length / 2;
    const perSlot: FuzzyCanonVariant[][] = [];
    for (let i = 0; i < sylCount; i++) {
      const variants = this.rawPairToCanons.get(rawSeq.slice(i * 2, i * 2 + 2));
      if (!variants || variants.length === 0) return [];
      perSlot.push(variants);
    }
    return combineSlotVariants(perSlot, maxVariants);
  }

  /** Expand an even-length canonical Xiaohe sequence (2..8 chars) into bounded canonical Xiaohe phrase keys. */
  expandCanonSequence(
    canonSeq: string,
    maxVariants = MAX_FUZZY_PHRASE_VARIANTS
  ): FuzzyCanonVariant[] {
    if (this.isEmpty || canonSeq.length < 2 || canonSeq.length % 2 !== 0) {
      return canonSeq.length >= 2 ? [{ canon: canonSeq, penalty: 0 }] : [];
    }
    const sylCount = canonSeq.length / 2;
    const perSlot: FuzzyCanonVariant[][] = [];
    for (let i = 0; i < sylCount; i++) {
      const pair = canonSeq.slice(i * 2, i * 2 + 2);
      perSlot.push(this.canonPairToVariants.get(pair) ?? [{ canon: pair, penalty: 0 }]);
    }
    return combineSlotVariants(perSlot, maxVariants);
  }

  /** Fuzzy-only Quanpin syllables (like `tin`, `din`, `ten`, `len`) that do not exist in standard Pinyin. */
  getFuzzyOnlyQuanpinSyllables(): ReadonlyMap<string, { canon: string; penalty: number }> {
    return this.fuzzyOnlyQuanpinMap;
  }
}

/**
 * Combine per-syllable fuzzy variants using bounded beam expansion (sorted by highest penalty /
 * smallest distortion) so even 4-syllable phrases with all 11 rules active execute in < 0.02ms.
 */
function combineSlotVariants(
  perSlot: FuzzyCanonVariant[][],
  maxVariants: number
): FuzzyCanonVariant[] {
  let beam: Array<{ canon: string; penalty: number; mutatedSlots: number }> = [
    { canon: '', penalty: 0, mutatedSlots: 0 },
  ];
  const maxMutatedSlots = perSlot.length <= 2 ? 2 : 2;

  for (const slot of perSlot) {
    const nextMap = new Map<string, { canon: string; penalty: number; mutatedSlots: number }>();
    const topSlot = slot.slice(0, 4);
    for (const state of beam) {
      for (const v of topSlot) {
        const isMutated = v.penalty < 0;
        const nextMutated = state.mutatedSlots + (isMutated ? 1 : 0);
        if (nextMutated > maxMutatedSlots) continue;
        const nextCanon = state.canon + v.canon;
        const nextPenalty = state.penalty + v.penalty;
        const prev = nextMap.get(nextCanon);
        if (!prev || nextPenalty > prev.penalty) {
          nextMap.set(nextCanon, {
            canon: nextCanon,
            penalty: nextPenalty,
            mutatedSlots: nextMutated,
          });
        }
      }
    }
    beam = Array.from(nextMap.values())
      .sort((a, b) => b.penalty - a.penalty || a.canon.localeCompare(b.canon))
      .slice(0, maxVariants);
    if (beam.length === 0) break;
  }

  return beam.map(({ canon, penalty }) => ({ canon, penalty }));
}

const indexCache = new Map<string, FuzzyPinyinIndex>();

/** Retrieve or build a cached `FuzzyPinyinIndex` for `(schemeId, rules)`. */
export function getFuzzyPinyinIndex(
  schemeId: ShuangpinSchemeId,
  rules: readonly FuzzyPinyinRuleId[]
): FuzzyPinyinIndex {
  const norm = normalizeFuzzyPinyinRules(rules).sort();
  const key = `${schemeId}:${norm.join(',')}`;
  let cached = indexCache.get(key);
  if (!cached) {
    cached = new FuzzyPinyinIndex(schemeId, norm);
    indexCache.set(key, cached);
  }
  return cached;
}

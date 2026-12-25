import type { InputSchemeId, UserLexiconData, UserLexiconEntryMeta } from '../shared/types';
import { getQuanpinIndex } from './quanpin';
import { getShuangpinAdapter } from './shuangpin';

const MAX_UNIGRAM_KEYS = 500;
const MAX_BIGRAM_KEYS = 500;
const MAX_CANDIDATES_PER_KEY = 6;

/**
 * Low-count threshold: a learned user word with `count <= 3` that recently surfaced in
 * Layer 1 output and was then manually modified by the user is likely an accidental earlier
 * selection and gets sharply demoted (or evicted if count === 1).
 */
export const LOW_COUNT_DEMOTE_THRESHOLD = 3;

/** Recency window (10 minutes) for detecting "recently appeared and then modified by user". */
export const RECENT_APPEARANCE_WINDOW_MS = 10 * 60 * 1000;

/** Minimum effective weight for a user word to actively boost / inject candidates. */
const MIN_ACTIVE_WEIGHT = 0.15;

function metaKey(rawLower: string, text: string): string {
  return `${rawLower}|${text}`;
}

function isPureCjkText(text: string): boolean {
  return /^[\u4e00-\u9fff]+$/.test(text);
}

function normalizeUserLexiconRaw(
  rawLower: string,
  text: string,
  scheme: InputSchemeId = 'xiaohe'
): string {
  if (scheme === 'quanpin') {
    if (isPureCjkText(text)) {
      const qpCanon = getQuanpinIndex().canonicalizeSequenceForText(rawLower, text);
      if (qpCanon) return qpCanon;
      // Fallback if caller already passed a canonical Xiaohe key
      const xh = getShuangpinAdapter('xiaohe');
      if (xh.isCodeString(rawLower) && rawLower.length === [...text].length * 2 && xh.isCompleteSequence(rawLower)) {
        return rawLower;
      }
    }
    return rawLower;
  }
  const adapter = getShuangpinAdapter(scheme);
  if (
    isPureCjkText(text) &&
    adapter.isCodeString(rawLower) &&
    rawLower.length === [...text].length * 2 &&
    adapter.isCompleteSequence(rawLower)
  ) {
    return adapter.toCanonicalSequence(rawLower) ?? rawLower;
  }
  return rawLower;
}

function normalizeContextKey(prevText?: string): string {
  const prevClean = prevText?.trim();
  if (!prevClean) return '';
  return prevClean.length > 4 ? prevClean.slice(-4) : prevClean;
}

function pruneRecord(
  map: Record<string, Record<string, number>>,
  maxKeys: number,
  onPruneKey?: (key: string, bucket: Record<string, number>) => void
): void {
  const keys = Object.keys(map);
  if (keys.length <= maxKeys) return;

  const scored = keys.map((k) => {
    const inner = map[k];
    let sum = 0;
    for (const v of Object.values(inner)) sum += v;
    return [k, sum] as const;
  });
  scored.sort((a, b) => b[1] - a[1]);

  const keep = new Set(scored.slice(0, maxKeys).map(([k]) => k));
  for (const k of keys) {
    if (!keep.has(k)) {
      const removed = map[k];
      delete map[k];
      onPruneKey?.(k, removed);
    }
  }
}

function setNestedWeight(
  map: Record<string, Record<string, number>>,
  key: string,
  text: string,
  value: number,
  onTrimmed?: (key: string, trimmedText: string) => void,
  protectedText?: string
): void {
  if (!key || !text) return;
  if (value <= MIN_ACTIVE_WEIGHT) {
    const bucket = map[key];
    if (bucket) {
      delete bucket[text];
      if (Object.keys(bucket).length === 0) {
        delete map[key];
      }
    }
    return;
  }

  let bucket = map[key];
  if (!bucket) {
    bucket = {};
    map[key] = bucket;
  }
  bucket[text] = Math.round(value * 100) / 100;

  const entries = Object.entries(bucket);
  if (entries.length > MAX_CANDIDATES_PER_KEY) {
    entries.sort((a, b) => {
      // Never immediately evict the just-confirmed candidate when a bucket is already full
      // of older entries (e.g. picking '齐' when 'qi' already had 6 older candidates).
      if (protectedText) {
        if (a[0] === protectedText && b[0] !== protectedText) return -1;
        if (b[0] === protectedText && a[0] !== protectedText) return 1;
      }
      return b[1] - a[1];
    });
    const trimmed: Record<string, number> = {};
    for (const [k, v] of entries.slice(0, MAX_CANDIDATES_PER_KEY)) {
      trimmed[k] = v;
    }
    for (const [k] of entries.slice(MAX_CANDIDATES_PER_KEY)) {
      onTrimmed?.(key, k);
    }
    map[key] = trimmed;
  }
}

function adjustNestedCount(
  map: Record<string, Record<string, number>>,
  key: string,
  text: string,
  delta: number
): void {
  if (!key || !text) return;
  const bucket = map[key];
  const next = (bucket?.[text] ?? 0) + delta;
  setNestedWeight(map, key, text, next);
}

/**
 * Persistent local self-learning user lexicon.
 *
 * Design principles:
 * 1. Focused strictly on manually corrected words/characters (never blindly memorizing unedited input).
 * 2. Idempotent revision support (`revertSelection`) so multi-pass edits on the same word/clause
 *    only remember the user's FINAL choice, leaving zero trace of intermediate drafts.
 * 3. Mistake demotion (`markAppeared` + `demoteIfLowCountAndRecent`): if a low-count user word
 *    (`count <= 3`) recently surfaced in Layer 1 and was then manually modified by the user,
 *    sharply reduce its weight (or evict it) so accidental typos don't stick forever.
 */
export class UserLexicon {
  private unigrams: Record<string, Record<string, number>> = {};
  private bigrams: Record<string, Record<string, number>> = {};
  private meta: Record<string, UserLexiconEntryMeta> = {};
  private updatedAt = 0;
  private scheme: InputSchemeId = 'xiaohe';

  constructor(initial?: UserLexiconData, scheme: InputSchemeId = 'xiaohe') {
    this.scheme = scheme;
    if (initial) {
      this.load(initial);
    }
  }

  setScheme(scheme: InputSchemeId): void {
    this.scheme = scheme;
  }

  getScheme(): InputSchemeId {
    return this.scheme;
  }

  getUpdatedAt(): number {
    return this.updatedAt;
  }

  load(data: UserLexiconData): void {
    this.unigrams = {};
    this.bigrams = {};
    this.meta = {};
    if (data?.unigrams) {
      for (const [k, bucket] of Object.entries(data.unigrams)) {
        if (!bucket || typeof bucket !== 'object') continue;
        for (const [text, val] of Object.entries(bucket)) {
          if (typeof val !== 'number') continue;
          // Auto-sanitize legacy poisoned multi-char clause fragments on load:
          // - Never retain >=5-char CJK sentence fragments (e.g. "啊现在很帮啊", "给安卓版加上").
          // - Drop 1-occurrence 4-char CJK entries (e.g. "现在况和", "睡眠模是") while keeping
          //   repeatedly confirmed 4-char idioms (count >= 2).
          if (isPureCjkText(text)) {
            const cjkLen = [...text].length;
            if (cjkLen >= 5) continue;
            if (cjkLen === 4 && val <= 1.05) continue;
          }
          const normKey = normalizeUserLexiconRaw(k, text, 'xiaohe');
          if (!this.unigrams[normKey]) this.unigrams[normKey] = {};
          const prev = this.unigrams[normKey][text] ?? 0;
          if (val > prev) {
            this.unigrams[normKey][text] = val;
          }
        }
      }
    }
    if (data?.bigrams) {
      for (const [k, bucket] of Object.entries(data.bigrams)) {
        if (!bucket || typeof bucket !== 'object') continue;
        const sep = k.lastIndexOf('|');
        const ctxPrefix = sep >= 0 ? k.slice(0, sep) : '';
        const bgRaw = sep >= 0 ? k.slice(sep + 1) : k;
        for (const [text, val] of Object.entries(bucket)) {
          if (typeof val !== 'number') continue;
          const normRaw = normalizeUserLexiconRaw(bgRaw, text, 'xiaohe');
          const normBgKey = sep >= 0 ? `${ctxPrefix}|${normRaw}` : normRaw;
          if (!this.bigrams[normBgKey]) this.bigrams[normBgKey] = {};
          const prev = this.bigrams[normBgKey][text] ?? 0;
          if (val > prev) {
            this.bigrams[normBgKey][text] = val;
          }
        }
      }
    }
    if (data?.meta) {
      for (const [mk, entry] of Object.entries(data.meta)) {
        if (!entry || typeof entry !== 'object' || typeof entry.weight !== 'number') continue;
        const sep = mk.indexOf('|');
        const rawPart = sep > 0 ? mk.slice(0, sep) : '';
        const textPart = sep > 0 ? mk.slice(sep + 1) : '';
        if (textPart && isPureCjkText(textPart)) {
          const cjkLen = [...textPart].length;
          if (cjkLen >= 5 || (cjkLen === 4 && entry.weight <= 1.05)) continue;
        }
        const normKey =
          rawPart && textPart
            ? metaKey(normalizeUserLexiconRaw(rawPart, textPart, 'xiaohe'), textPart)
            : mk;
        const nextEntry: UserLexiconEntryMeta = {
          count: typeof entry.count === 'number' ? entry.count : Math.max(1, Math.round(entry.weight)),
          weight: entry.weight,
          lastConfirmedAt: typeof entry.lastConfirmedAt === 'number' ? entry.lastConfirmedAt : 0,
          lastAppearedAt: typeof entry.lastAppearedAt === 'number' ? entry.lastAppearedAt : 0,
          demotions: typeof entry.demotions === 'number' ? entry.demotions : 0,
        };
        const existing = this.meta[normKey];
        if (!existing || nextEntry.weight > existing.weight) {
          this.meta[normKey] = {
            count: existing ? Math.max(existing.count, nextEntry.count) : nextEntry.count,
            weight: nextEntry.weight,
            lastConfirmedAt: existing
              ? Math.max(existing.lastConfirmedAt, nextEntry.lastConfirmedAt)
              : nextEntry.lastConfirmedAt,
            lastAppearedAt: existing
              ? Math.max(existing.lastAppearedAt, nextEntry.lastAppearedAt)
              : nextEntry.lastAppearedAt,
            demotions: existing ? Math.min(existing.demotions, nextEntry.demotions) : nextEntry.demotions,
          };
        }
      }
    }
    // Backfill metadata for legacy persisted unigrams that predate `meta`
    for (const [rawLower, bucket] of Object.entries(this.unigrams)) {
      for (const [text, val] of Object.entries(bucket)) {
        const mk = metaKey(rawLower, text);
        if (!this.meta[mk] && val > MIN_ACTIVE_WEIGHT) {
          this.meta[mk] = {
            count: Math.max(1, Math.round(val)),
            weight: val,
            lastConfirmedAt: data?.updatedAt ?? 0,
            lastAppearedAt: 0,
            demotions: 0,
          };
        }
      }
    }
    this.updatedAt = data?.updatedAt ?? 0;
  }

  exportData(): UserLexiconData {
    return {
      unigrams: this.unigrams,
      bigrams: this.bigrams,
      meta: this.meta,
      updatedAt: this.updatedAt,
    };
  }

  hasLearnedWord(raw: string, text: string, scheme?: InputSchemeId): boolean {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return false;
    const normKey = normalizeUserLexiconRaw(rawLower, chosen, scheme ?? this.scheme);
    return this.getEffectiveWeight(normKey, chosen) > MIN_ACTIVE_WEIGHT;
  }

  getEntryMeta(raw: string, text: string, scheme?: InputSchemeId): UserLexiconEntryMeta | null {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return null;
    const normKey = normalizeUserLexiconRaw(rawLower, chosen, scheme ?? this.scheme);
    const entry = this.meta[metaKey(normKey, chosen)];
    return entry ? { ...entry } : null;
  }

  private getEffectiveWeight(rawLower: string, text: string): number {
    const m = this.meta[metaKey(rawLower, text)];
    if (m) return m.weight;
    return this.unigrams[rawLower]?.[text] ?? 0;
  }

  recordSelection(
    raw: string,
    text: string,
    prevText?: string,
    now = Date.now(),
    scheme?: InputSchemeId
  ): void {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return;
    // Never memorize >=5-char CJK sentence fragments as unigram dictionary entries
    if (isPureCjkText(chosen) && [...chosen].length >= 5) return;

    const normKey = normalizeUserLexiconRaw(rawLower, chosen, scheme ?? this.scheme);
    const mk = metaKey(normKey, chosen);
    const prevMeta = this.meta[mk];
    const nextCount = (prevMeta?.count ?? 0) + 1;
    const nextWeight = Math.min(20, (prevMeta ? Math.max(0, prevMeta.weight) : 0) + 1.0);

    this.meta[mk] = {
      count: nextCount,
      weight: Math.round(nextWeight * 100) / 100,
      lastConfirmedAt: now,
      lastAppearedAt: prevMeta?.lastAppearedAt ?? 0,
      demotions: prevMeta?.demotions ?? 0,
    };

    setNestedWeight(
      this.unigrams,
      normKey,
      chosen,
      nextWeight,
      (k, trimmedText) => {
        delete this.meta[metaKey(k, trimmedText)];
      },
      chosen
    );
    pruneRecord(this.unigrams, MAX_UNIGRAM_KEYS, (k, bucket) => {
      for (const t of Object.keys(bucket)) {
        delete this.meta[metaKey(k, t)];
      }
    });

    const ctxKey = normalizeContextKey(prevText);
    if (ctxKey) {
      adjustNestedCount(this.bigrams, `${ctxKey}|${normKey}`, chosen, 1);
      pruneRecord(this.bigrams, MAX_BIGRAM_KEYS);
    }

    this.updatedAt = now;
  }

  /**
   * Rewind a previous tentative learning from the SAME clause when the user re-edits that
   * word/clause multiple times, ensuring only the LAST final edit is remembered.
   */
  revertSelection(raw: string, text: string, prevText?: string, scheme?: InputSchemeId): void {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return;

    const normKey = normalizeUserLexiconRaw(rawLower, chosen, scheme ?? this.scheme);
    const mk = metaKey(normKey, chosen);
    const entry = this.meta[mk];
    if (entry) {
      const nextCount = Math.max(0, entry.count - 1);
      const nextWeight = Math.max(0, Math.round((entry.weight - 1.0) * 100) / 100);
      if (nextCount <= 0 || nextWeight <= MIN_ACTIVE_WEIGHT) {
        delete this.meta[mk];
        setNestedWeight(this.unigrams, normKey, chosen, 0);
      } else {
        entry.count = nextCount;
        entry.weight = nextWeight;
        setNestedWeight(this.unigrams, normKey, chosen, nextWeight);
      }
    } else if (this.unigrams[normKey]?.[chosen]) {
      adjustNestedCount(this.unigrams, normKey, chosen, -1);
    }

    const ctxKey = normalizeContextKey(prevText);
    if (ctxKey) {
      adjustNestedCount(this.bigrams, `${ctxKey}|${normKey}`, chosen, -1);
    }

    this.updatedAt = Date.now();
  }

  /**
   * Mark an existing learned user word as having just surfaced in Layer 1 output.
   * Never creates new entries — only updates `lastAppearedAt` on already-learned words.
   */
  markAppeared(raw: string, text: string, now = Date.now(), scheme?: InputSchemeId): void {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return;

    const normKey = normalizeUserLexiconRaw(rawLower, chosen, scheme ?? this.scheme);
    const mk = metaKey(normKey, chosen);
    const existing = this.meta[mk];
    if (existing && existing.weight > MIN_ACTIVE_WEIGHT) {
      existing.lastAppearedAt = now;
      return;
    }
    const legacyVal = this.unigrams[normKey]?.[chosen];
    if (legacyVal && legacyVal > MIN_ACTIVE_WEIGHT) {
      this.meta[mk] = {
        count: Math.max(1, Math.round(legacyVal)),
        weight: legacyVal,
        lastConfirmedAt: this.updatedAt,
        lastAppearedAt: now,
        demotions: 0,
      };
    }
  }

  /**
   * Demote a learned user word when BOTH conditions hold:
   *  1. It has a low occurrence count (`count <= LOW_COUNT_DEMOTE_THRESHOLD`), AND
   *  2. It appeared recently (either in the same clause or within `RECENT_APPEARANCE_WINDOW_MS`)
   *     and was then manually modified by the user.
   *
   * Returns true if the word's weight was reduced (or evicted).
   */
  demoteIfLowCountAndRecent(
    raw: string,
    rejectedText: string,
    prevText?: string,
    opts?: { appearedInSameClause?: boolean; now?: number; scheme?: InputSchemeId }
  ): boolean {
    const rawLower = raw.trim().toLowerCase();
    const rejected = rejectedText.trim();
    if (!rawLower || !rejected) return false;

    const normKey = normalizeUserLexiconRaw(rawLower, rejected, opts?.scheme ?? this.scheme);
    const mk = metaKey(normKey, rejected);
    let entry = this.meta[mk];
    if (!entry) {
      const legacyVal = this.unigrams[normKey]?.[rejected];
      if (!legacyVal || legacyVal <= MIN_ACTIVE_WEIGHT) return false;
      entry = {
        count: Math.max(1, Math.round(legacyVal)),
        weight: legacyVal,
        lastConfirmedAt: this.updatedAt,
        lastAppearedAt: 0,
        demotions: 0,
      };
      this.meta[mk] = entry;
    }

    if (entry.weight <= MIN_ACTIVE_WEIGHT) return false;
    if (entry.count > LOW_COUNT_DEMOTE_THRESHOLD) return false;

    const now = opts?.now ?? Date.now();
    const appearedRecently =
      Boolean(opts?.appearedInSameClause) ||
      (entry.lastAppearedAt > 0 && now - entry.lastAppearedAt <= RECENT_APPEARANCE_WINDOW_MS) ||
      (entry.lastConfirmedAt > 0 && now - entry.lastConfirmedAt <= RECENT_APPEARANCE_WINDOW_MS);

    if (!appearedRecently) return false;

    entry.demotions += 1;
    if (entry.count <= 1) {
      // Single-occurrence word rejected right after appearing -> almost certainly accidental; evict!
      entry.count = 0;
      entry.weight = 0;
    } else {
      // Low-count (2..3) word rejected after appearing -> sharply reduce weight & count
      entry.count = Math.max(0, entry.count - 1);
      entry.weight = Math.max(0, Math.round((entry.weight * 0.35 - 0.5) * 100) / 100);
    }

    if (entry.weight <= MIN_ACTIVE_WEIGHT) {
      delete this.meta[mk];
      setNestedWeight(this.unigrams, normKey, rejected, 0);
    } else {
      setNestedWeight(this.unigrams, normKey, rejected, entry.weight);
    }

    // Also demote matching contextual bigram if present
    const ctxKey = normalizeContextKey(prevText);
    if (ctxKey) {
      const bgKey = `${ctxKey}|${normKey}`;
      const prevBg = this.bigrams[bgKey]?.[rejected];
      if (prevBg && prevBg > 0) {
        const nextBg = entry.weight <= MIN_ACTIVE_WEIGHT ? 0 : Math.max(0, prevBg * 0.4 - 0.5);
        setNestedWeight(this.bigrams, bgKey, rejected, nextBg);
      }
    }

    this.updatedAt = now;
    return true;
  }

  /**
   * When the user confirms `(raw, chosenText)`, inspect any OTHER low-count learned candidates
   * under the same `raw` code (mirroring `getLearnedCandidates`'s dual-bucket isolation for
   * non-CJK vs scheme-canonicalized CJK) that appeared recently and demote them.
   */
  demoteCompetingRecentLowCountWords(
    raw: string,
    chosenText: string,
    prevText?: string,
    now = Date.now(),
    scheme?: InputSchemeId
  ): string[] {
    const rawLower = raw.trim().toLowerCase();
    const chosen = chosenText.trim();
    if (!rawLower || !chosen) return [];

    const activeScheme = scheme ?? this.scheme;
    const adapter = getShuangpinAdapter(activeScheme);
    const demoted: string[] = [];
    const seen = new Set<string>();

    const inspectBucket = (
      bucketKey: string,
      filter: 'all' | 'cjk-only' | 'non-cjk-only'
    ): void => {
      const bucket = this.unigrams[bucketKey];
      if (!bucket) return;
      for (const candidate of Object.keys(bucket)) {
        if (candidate === chosen || seen.has(candidate)) continue;
        const isCjk = isPureCjkText(candidate);
        if (filter === 'cjk-only' && !isCjk) continue;
        if (filter === 'non-cjk-only' && isCjk) continue;
        if (
          this.demoteIfLowCountAndRecent(bucketKey, candidate, prevText, {
            appearedInSameClause: false,
            now,
            scheme: 'xiaohe',
          })
        ) {
          seen.add(candidate);
          demoted.push(candidate);
        }
      }
    };

    if (activeScheme === 'quanpin') {
      inspectBucket(rawLower, 'non-cjk-only');
      const seg = getQuanpinIndex().segmentQuick(rawLower);
      if (seg) {
        inspectBucket(seg.canons.join(''), 'cjk-only');
      }
    } else {
      inspectBucket(rawLower, adapter.id === 'xiaohe' ? 'all' : 'non-cjk-only');
      if (adapter.isCodeString(rawLower) && adapter.isCompleteSequence(rawLower)) {
        const canon = adapter.toCanonicalSequence(rawLower);
        if (canon && (adapter.id !== 'xiaohe' || canon !== rawLower)) {
          inspectBucket(canon, 'cjk-only');
        }
      }
    }

    return demoted;
  }

  getUnigramBoost(rawLower: string, text: string, scheme?: InputSchemeId): number {
    const normKey = normalizeUserLexiconRaw(rawLower, text, scheme ?? this.scheme);
    const weight = this.getEffectiveWeight(normKey, text);
    if (weight <= MIN_ACTIVE_WEIGHT) return 0;
    if (weight < 1) {
      return Math.round(weight * 1.8 * 1000) / 1000;
    }
    return Math.min(4.8, 2.0 + Math.log1p(weight) * 1.15);
  }

  getBigramBoost(prevText: string, rawLower: string, text: string, scheme?: InputSchemeId): number {
    if (!prevText) return 0;
    const ctxKey = normalizeContextKey(prevText);
    const normKey = normalizeUserLexiconRaw(rawLower, text, scheme ?? this.scheme);
    const count = this.bigrams[`${ctxKey}|${normKey}`]?.[text];
    if (!count || count <= MIN_ACTIVE_WEIGHT) return 0;
    if (count < 1) {
      return Math.round(count * 1.9 * 1000) / 1000;
    }
    return Math.min(4.5, 2.2 + Math.log1p(count) * 1.1);
  }

  getLearnedCandidates(rawLower: string, schemeOverride?: InputSchemeId): Array<{ text: string; count: number }> {
    const out = new Map<string, number>();
    const activeScheme = schemeOverride ?? this.scheme;
    const adapter = getShuangpinAdapter(activeScheme);
    const addBucket = (key: string, filter: 'all' | 'cjk-only' | 'non-cjk-only'): void => {
      const bucket = this.unigrams[key];
      if (!bucket) return;
      for (const text of Object.keys(bucket)) {
        const isCjk = isPureCjkText(text);
        if (filter === 'cjk-only' && !isCjk) continue;
        if (filter === 'non-cjk-only' && isCjk) continue;
        const count = this.getEffectiveWeight(key, text);
        if (count > MIN_ACTIVE_WEIGHT) {
          const prev = out.get(text) ?? 0;
          if (count > prev) {
            out.set(text, count);
          }
        }
      }
    };
    if (activeScheme === 'quanpin') {
      addBucket(rawLower, 'non-cjk-only');
      const seg = getQuanpinIndex().segmentQuick(rawLower);
      if (seg) {
        addBucket(seg.canons.join(''), 'cjk-only');
      }
    } else {
      addBucket(rawLower, adapter.id === 'xiaohe' ? 'all' : 'non-cjk-only');
      if (adapter.isCodeString(rawLower) && adapter.isCompleteSequence(rawLower)) {
        const canon = adapter.toCanonicalSequence(rawLower);
        if (canon && (adapter.id !== 'xiaohe' || canon !== rawLower)) {
          addBucket(canon, 'cjk-only');
        }
      }
    }
    return Array.from(out.entries())
      .map(([text, count]) => ({ text, count }))
      .sort((a, b) => b.count - a.count);
  }

  hasEnglishPrefix(lowerPrefix: string): boolean {
    const prefix = lowerPrefix.trim().toLowerCase();
    if (!prefix || !/^[a-z]+$/.test(prefix)) return false;
    for (const [rawKey, bucket] of Object.entries(this.unigrams)) {
      if (rawKey.length < 3 || !/^[a-z]+$/.test(rawKey) || !rawKey.startsWith(prefix)) {
        continue;
      }
      let bestEn = 0;
      let bestZh = 0;
      for (const text of Object.keys(bucket)) {
        const w = this.getEffectiveWeight(rawKey, text);
        if (w <= MIN_ACTIVE_WEIGHT) continue;
        if (/[\u4e00-\u9fff]/.test(text)) {
          if (w > bestZh) bestZh = w;
        } else if (/^[A-Za-z0-9_.'/-]+$/.test(text)) {
          if (w > bestEn) bestEn = w;
        }
      }
      if (bestEn > 0 && bestEn > bestZh) {
        return true;
      }
    }
    return false;
  }

  getMaxLearnedKeyLength(): number {
    let maxLen = 0;
    for (const [k, bucket] of Object.entries(this.unigrams)) {
      if (k.length > maxLen && k.length <= 16 && k.length % 2 === 0) {
        const hasActive = Object.keys(bucket).some(
          (t) => this.getEffectiveWeight(k, t) > MIN_ACTIVE_WEIGHT
        );
        if (hasActive) {
          maxLen = k.length;
        }
      }
    }
    return maxLen;
  }
}

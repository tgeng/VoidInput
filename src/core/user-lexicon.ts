import type { UserLexiconData } from '../shared/types';

const MAX_UNIGRAM_KEYS = 500;
const MAX_BIGRAM_KEYS = 500;
const MAX_CANDIDATES_PER_KEY = 6;

function pruneRecord(map: Record<string, Record<string, number>>, maxKeys: number): void {
  const keys = Object.keys(map);
  if (keys.length <= maxKeys) return;

  // Keep highest total-count entries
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
      delete map[k];
    }
  }
}

function incrementNested(
  map: Record<string, Record<string, number>>,
  key: string,
  text: string
): void {
  if (!key || !text) return;
  let bucket = map[key];
  if (!bucket) {
    bucket = {};
    map[key] = bucket;
  }
  bucket[text] = (bucket[text] ?? 0) + 1;

  // Keep per-key candidate map compact
  const entries = Object.entries(bucket);
  if (entries.length > MAX_CANDIDATES_PER_KEY) {
    entries.sort((a, b) => b[1] - a[1]);
    const trimmed: Record<string, number> = {};
    for (const [k, v] of entries.slice(0, MAX_CANDIDATES_PER_KEY)) {
      trimmed[k] = v;
    }
    map[key] = trimmed;
  }
}

/**
 * Persistent local self-learning user lexicon.
 * Records every manual candidate selection (both unigram `raw -> text` and
 * contextual bigram `prevText|raw -> text`) so Layer 1 adapts immediately
 * to the user's vocabulary and phrasing preferences.
 */
export class UserLexicon {
  private unigrams: Record<string, Record<string, number>> = {};
  private bigrams: Record<string, Record<string, number>> = {};
  private updatedAt = 0;

  constructor(initial?: UserLexiconData) {
    if (initial) {
      this.load(initial);
    }
  }

  load(data: UserLexiconData): void {
    this.unigrams = {};
    this.bigrams = {};
    if (data?.unigrams) {
      for (const [k, bucket] of Object.entries(data.unigrams)) {
        if (bucket && typeof bucket === 'object') {
          this.unigrams[k] = { ...bucket };
        }
      }
    }
    if (data?.bigrams) {
      for (const [k, bucket] of Object.entries(data.bigrams)) {
        if (bucket && typeof bucket === 'object') {
          this.bigrams[k] = { ...bucket };
        }
      }
    }
    this.updatedAt = data?.updatedAt ?? 0;
  }

  exportData(): UserLexiconData {
    return {
      unigrams: this.unigrams,
      bigrams: this.bigrams,
      updatedAt: this.updatedAt,
    };
  }

  recordSelection(raw: string, text: string, prevText?: string): void {
    const rawLower = raw.trim().toLowerCase();
    const chosen = text.trim();
    if (!rawLower || !chosen) return;

    incrementNested(this.unigrams, rawLower, chosen);
    pruneRecord(this.unigrams, MAX_UNIGRAM_KEYS);

    const prevClean = prevText?.trim();
    if (prevClean) {
      // Keep last 4 chars of prevText as context key so long words still match cleanly
      const ctxKey = prevClean.length > 4 ? prevClean.slice(-4) : prevClean;
      incrementNested(this.bigrams, `${ctxKey}|${rawLower}`, chosen);
      pruneRecord(this.bigrams, MAX_BIGRAM_KEYS);
    }

    this.updatedAt = Date.now();
  }

  getUnigramBoost(rawLower: string, text: string): number {
    const count = this.unigrams[rawLower]?.[text];
    if (!count || count <= 0) return 0;
    return Math.min(4.8, 2.0 + Math.log1p(count) * 1.15);
  }

  getBigramBoost(prevText: string, rawLower: string, text: string): number {
    if (!prevText) return 0;
    const ctxKey = prevText.length > 4 ? prevText.slice(-4) : prevText;
    const count = this.bigrams[`${ctxKey}|${rawLower}`]?.[text];
    if (!count || count <= 0) return 0;
    return Math.min(4.5, 2.2 + Math.log1p(count) * 1.1);
  }

  getLearnedCandidates(rawLower: string): Array<{ text: string; count: number }> {
    const bucket = this.unigrams[rawLower];
    if (!bucket) return [];
    return Object.entries(bucket)
      .filter(([, c]) => c > 0)
      .sort((a, b) => b[1] - a[1])
      .map(([text, count]) => ({ text, count }));
  }

  getMaxLearnedKeyLength(): number {
    let maxLen = 0;
    for (const k of Object.keys(this.unigrams)) {
      if (k.length > maxLen && k.length <= 16 && k.length % 2 === 0) {
        maxLen = k.length;
      }
    }
    return maxLen;
  }
}

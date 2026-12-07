import { BILINGUAL_HOMOGRAPHS, CHINESE_PUNCTUATION_MAP } from '../shared/constants';
import type {
  DecodedSegment,
  HotwordBundle,
  LexiconData,
  SegmentLang,
} from '../shared/types';
import { EnglishSpellChecker } from './spell-correct';
import { hasIllegalXiaohePair, XIAOHE_TO_PINYIN_MAP } from './xiaohe';

export interface ClauseToken {
  kind: 'word' | 'space' | 'punct';
  raw: string;
}

export interface DecodeOptions {
  autoSpaceCjkLatin?: boolean;
  autoPunctuation?: boolean;
}

export interface RenderedSpan {
  segmentId: string;
  index: number;
  start: number;
  end: number;
  prefixSpaceLen: number;
}

export interface RenderedClause {
  text: string;
  spans: RenderedSpan[];
}

const CHAR_BASELINE = 16.8;
const PHRASE_BASELINE = 12.0;
const MULTI_CHAR_BONUS = 3.0;
const EN_BASELINE = 17.3;
const ILLEGAL_XIAOHE_EN_BONUS = 2.5;
const LIVE_PREFIX_SCORE = -4.5;
const TRAILING_RAW_PENALTY = -4.0;
const NON_TRAILING_RAW_PENALTY = -10.0;
const UNMATCHED_RAW_SCORE = -25.0;
const TYPO_PENALTY_PER_EDIT = 6.0;

const ZH_SAME_LANG_BONUS = 2.6;
const EN_SAME_LANG_BONUS = 2.4;
const SWITCH_LANG_PENALTY = -2.5;
const MARGIN_UNCERTAIN_THRESHOLD = 1.8;

const HOTWORD_ZH_CHAR_SCORE = 16.8;
const HOTWORD_ZH_PHRASE_SCORE = 15.5;

const CJK_PUNCT_REGEX = /^[，。？！；：（）《》、]$/;

function clampConfidence(margin: number): number {
  const raw = 1 / (1 + Math.exp(-(margin - 1.0)));
  return Math.round(Math.min(0.99, Math.max(0.1, raw)) * 1000) / 1000;
}

function dedupeStrings(items: string[], maxCount = 10): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const item of items) {
    if (!item || seen.has(item)) continue;
    seen.add(item);
    out.push(item);
    if (out.length >= maxCount) break;
  }
  return out;
}

function ensureRawFallback(alts: string[], raw: string): string[] {
  const deduped = dedupeStrings(alts, 10);
  if (!deduped.includes(raw)) {
    deduped.push(raw);
  }
  return deduped;
}

interface ScoredCandidate {
  text: string;
  score: number;
}

interface SegmentDraft {
  raw: string;
  text: string;
  lang: SegmentLang;
  alternatives: string[];
  score: number;
  secondScore: number;
  spaceBefore: boolean;
}

interface TokenHypothesis {
  lang: SegmentLang;
  totalScore: number;
  segments: SegmentDraft[];
  /** Best non-selected alternative text(s) for cross-language merging */
  topTexts: string[];
}

interface WordItem {
  tokenIndex: number;
  raw: string;
  lower: string;
  spaceBefore: boolean;
  isTrailing: boolean;
}

interface PunctItem {
  tokenIndex: number;
  raw: string;
  spaceBefore: boolean;
}

/**
 * Renders decoded segments into a plain string plus UTF-16 offset spans for caret mapping.
 */
export function renderSegmentsWithSpans(
  segments: DecodedSegment[],
  autoSpaceCjkLatin = true
): RenderedClause {
  let text = '';
  const spans: RenderedSpan[] = [];

  for (let i = 0; i < segments.length; i++) {
    const cur = segments[i];
    let prefixSpaceLen = 0;

    if (i > 0) {
      const prev = segments[i - 1];
      const prevIsLatin = prev.lang === 'en';
      const curIsLatin = cur.lang === 'en';

      if (cur.lang === 'zh') {
        if (prevIsLatin) {
          prefixSpaceLen = autoSpaceCjkLatin ? 1 : 0;
        } else if (prev.lang === 'raw' && cur.spaceBefore) {
          prefixSpaceLen = autoSpaceCjkLatin ? 1 : 0;
        } else {
          prefixSpaceLen = 0;
        }
      } else if (curIsLatin) {
        if (prev.lang === 'zh') {
          prefixSpaceLen = autoSpaceCjkLatin ? 1 : 0;
        } else if (prevIsLatin || prev.lang === 'raw') {
          prefixSpaceLen = cur.spaceBefore ? 1 : 0;
        } else if (prev.lang === 'punct') {
          const isFullwidth = CJK_PUNCT_REGEX.test(prev.text);
          const isOpener = prev.text === '(' || prev.text === '[' || prev.text === '（' || prev.text === '《';
          prefixSpaceLen = !isFullwidth && !isOpener && cur.spaceBefore ? 1 : 0;
        }
      } else if (cur.lang === 'raw') {
        // Incomplete Xiaohe trailing keystroke ('nih' -> '你h') has spaceBefore=false -> no CJK-Latin gap.
        prefixSpaceLen = cur.spaceBefore ? 1 : 0;
      } else if (cur.lang === 'punct') {
        if (
          cur.spaceBefore &&
          (cur.text === '(' || cur.text === '[') &&
          (prevIsLatin || prev.lang === 'raw')
        ) {
          prefixSpaceLen = 1;
        } else {
          prefixSpaceLen = 0;
        }
      }
    }

    if (prefixSpaceLen > 0) {
      text += ' ';
    }
    const start = text.length;
    text += cur.text;
    const end = text.length;

    spans.push({
      segmentId: cur.id,
      index: i,
      start,
      end,
      prefixSpaceLen,
    });
  }

  return { text, spans };
}

export class JointDecoder {
  private readonly lexicon: LexiconData;
  private readonly spellChecker: EnglishSpellChecker;
  private hotwords: HotwordBundle | null = null;
  private maxPhraseKeyLen = 8;

  constructor(lexicon: LexiconData) {
    this.lexicon = lexicon;
    this.spellChecker = new EnglishSpellChecker(lexicon.english);
  }

  setHotwords(bundle: HotwordBundle): void {
    this.hotwords = bundle;
    this.spellChecker.setHotwords(bundle.enMap ?? {});

    let maxLen = 8;
    if (bundle.zhMap) {
      for (const key of Object.keys(bundle.zhMap)) {
        if (key.length > maxLen && key.length <= 16 && key.length % 2 === 0) {
          maxLen = key.length;
        }
      }
    }
    this.maxPhraseKeyLen = maxLen;
  }

  private getZhCharCandidates(code: string): ScoredCandidate[] {
    const out: ScoredCandidate[] = [];
    const seen = new Set<string>();

    const hwList = this.hotwords?.zhMap?.[code];
    if (hwList) {
      for (let i = 0; i < hwList.length; i++) {
        const term = hwList[i];
        if (!term || seen.has(term)) continue;
        seen.add(term);
        out.push({ text: term, score: HOTWORD_ZH_CHAR_SCORE - i * 0.1 });
      }
    }

    const lexList = this.lexicon.chars[code];
    if (lexList) {
      for (const [ch, freq] of lexList) {
        if (seen.has(ch)) continue;
        seen.add(ch);
        out.push({ text: ch, score: freq });
      }
    }

    const homo = BILINGUAL_HOMOGRAPHS[code];
    if (homo) {
      for (let i = 0; i < homo.zh.length; i++) {
        const term = homo.zh[i];
        if ([...term].length === 1 && !seen.has(term)) {
          seen.add(term);
          out.push({ text: term, score: 8.5 - i * 0.2 });
        }
      }
    }

    return out;
  }

  private getZhPhraseCandidates(code: string): ScoredCandidate[] {
    const out: ScoredCandidate[] = [];
    const seen = new Set<string>();

    const hwList = this.hotwords?.zhMap?.[code];
    if (hwList) {
      for (let i = 0; i < hwList.length; i++) {
        const term = hwList[i];
        if (!term || seen.has(term)) continue;
        seen.add(term);
        out.push({ text: term, score: HOTWORD_ZH_PHRASE_SCORE - i * 0.1 });
      }
    }

    const lexList = this.lexicon.phrases[code];
    if (lexList) {
      for (const [phrase, freq] of lexList) {
        if (seen.has(phrase)) continue;
        seen.add(phrase);
        out.push({ text: phrase, score: freq });
      }
    }

    const homo = BILINGUAL_HOMOGRAPHS[code];
    if (homo) {
      for (let i = 0; i < homo.zh.length; i++) {
        const term = homo.zh[i];
        if ([...term].length >= 2 && !seen.has(term)) {
          seen.add(term);
          out.push({ text: term, score: 4.5 - i * 0.2 });
        }
      }
    }

    return out;
  }

  private solveChineseHypothesis(word: WordItem): TokenHypothesis | null {
    const { raw, lower, spaceBefore, isTrailing } = word;
    const len = lower.length;
    if (len < 2 || hasIllegalXiaohePair(lower)) {
      return null;
    }

    const evenLen = len - (len % 2);
    const hasTrailingKey = len % 2 === 1;

    interface DpNode {
      score: number;
      secondScore: number;
      prevPos: number;
      sliceRaw: string;
      cands: ScoredCandidate[];
      edgeScore: number;
      secondEdgeScore: number;
    }

    const dp: Array<DpNode | null> = new Array(evenLen + 1).fill(null);
    dp[0] = {
      score: 0,
      secondScore: -Infinity,
      prevPos: -1,
      sliceRaw: '',
      cands: [],
      edgeScore: 0,
      secondEdgeScore: -Infinity,
    };

    for (let pos = 0; pos < evenLen; pos += 2) {
      const cur = dp[pos];
      if (!cur) continue;

      // 1. Single 2-key Xiaohe syllable
      const code2 = lower.slice(pos, pos + 2);
      const charCands = this.getZhCharCandidates(code2);
      let effectiveCharCands = charCands;
      if (effectiveCharCands.length === 0) {
        const pyFallback = XIAOHE_TO_PINYIN_MAP[code2]?.[0];
        if (pyFallback) {
          effectiveCharCands = [{ text: pyFallback, score: 2.0 }];
        }
      }
      if (effectiveCharCands.length > 0) {
        const joinPenalty = pos > 0 ? -1.5 : 0;
        const edgeScore = effectiveCharCands[0].score - CHAR_BASELINE + joinPenalty;
        const secondEdgeScore =
          effectiveCharCands.length > 1
            ? effectiveCharCands[1].score - CHAR_BASELINE + joinPenalty
            : edgeScore - 8.0;
        const nextScore = cur.score + edgeScore;
        const existing = dp[pos + 2];
        const candidateSecond = Math.max(
          cur.secondScore + edgeScore,
          cur.score + secondEdgeScore
        );
        if (!existing || nextScore > existing.score) {
          const altScore = existing
            ? Math.max(existing.score, candidateSecond)
            : candidateSecond;
          dp[pos + 2] = {
            score: nextScore,
            secondScore: altScore,
            prevPos: pos,
            sliceRaw: raw.slice(pos, pos + 2),
            cands: effectiveCharCands,
            edgeScore,
            secondEdgeScore,
          };
        } else if (nextScore > existing.secondScore) {
          existing.secondScore = nextScore;
        }
      }

      // 2. Multi-syllable Xiaohe phrases (len 4, 6, 8, ... up to maxPhraseKeyLen)
      const maxEdge = Math.min(this.maxPhraseKeyLen, evenLen - pos);
      for (let edgeLen = 4; edgeLen <= maxEdge; edgeLen += 2) {
        const phraseCode = lower.slice(pos, pos + edgeLen);
        const phraseCands = this.getZhPhraseCandidates(phraseCode);
        if (phraseCands.length === 0) continue;

        const charCount = edgeLen / 2;
        const bonus = (charCount - 2) * MULTI_CHAR_BONUS;
        const edgeScore = phraseCands[0].score - PHRASE_BASELINE + bonus;
        const secondEdgeScore =
          phraseCands.length > 1
            ? phraseCands[1].score - PHRASE_BASELINE + bonus
            : edgeScore - 8.0;
        const nextScore = cur.score + edgeScore;

        const targetPos = pos + edgeLen;
        const existing = dp[targetPos];
        const candidateSecond = Math.max(
          cur.secondScore + edgeScore,
          cur.score + secondEdgeScore
        );
        if (!existing || nextScore > existing.score) {
          const altScore = existing
            ? Math.max(existing.score, candidateSecond)
            : candidateSecond;
          dp[targetPos] = {
            score: nextScore,
            secondScore: altScore,
            prevPos: pos,
            sliceRaw: raw.slice(pos, pos + edgeLen),
            cands: phraseCands,
            edgeScore,
            secondEdgeScore,
          };
        } else if (nextScore > existing.secondScore) {
          existing.secondScore = nextScore;
        }
      }
    }

    const endNode = dp[evenLen];
    if (!endNode) return null;

    // Backtrack optimal segmentation
    const chain: DpNode[] = [];
    let cursor = evenLen;
    while (cursor > 0) {
      const node = dp[cursor];
      if (!node || node.prevPos < 0) return null;
      chain.push(node);
      cursor = node.prevPos;
    }
    chain.reverse();

    const segments: SegmentDraft[] = [];
    for (let i = 0; i < chain.length; i++) {
      const step = chain[i];
      const top1 = step.cands[0];
      let stepSecond = step.secondEdgeScore;
      // If a single whole-word edge beat a multi-step split at the final node, compare against split score
      if (chain.length === 1 && endNode.secondScore > -Infinity) {
        const splitMarginScore = endNode.secondScore;
        if (splitMarginScore > stepSecond) {
          stepSecond = splitMarginScore;
        }
      }
      const stepTopScore = chain.length === 1 ? endNode.score : step.edgeScore;

      segments.push({
        raw: step.sliceRaw,
        text: top1.text,
        lang: 'zh',
        alternatives: step.cands.slice(0, 6).map((c) => c.text),
        score: stepTopScore,
        secondScore: stepSecond,
        spaceBefore: i === 0 ? spaceBefore : false,
      });
    }

    let totalScore = endNode.score;
    if (hasTrailingKey) {
      const trailingChar = raw[len - 1];
      const penalty = isTrailing ? TRAILING_RAW_PENALTY : NON_TRAILING_RAW_PENALTY;
      totalScore += penalty;
      segments.push({
        raw: trailingChar,
        text: trailingChar,
        lang: 'raw',
        alternatives: [trailingChar],
        score: penalty,
        secondScore: penalty - 5.0,
        spaceBefore: false,
      });
    }

    return {
      lang: 'zh',
      totalScore,
      segments,
      topTexts: chain.length === 1 ? chain[0].cands.slice(0, 4).map((c) => c.text) : [segments.map((s) => s.text).join('')],
    };
  }

  private buildEnglishHypothesis(word: WordItem): TokenHypothesis | null {
    const { raw, lower, spaceBefore, isTrailing } = word;
    if (lower.length < 2) return null;

    const illegalXiaohe = hasIllegalXiaohePair(lower);
    const illegalBonus = illegalXiaohe ? ILLEGAL_XIAOHE_EN_BONUS : 0;

    // 1. Exact lexicon or hotword match
    const exact = this.spellChecker.lookupExact(lower);
    if (exact) {
      let displayText = exact.word;
      if (!exact.isHotword && exact.word === exact.lower && raw !== lower) {
        // Preserve user's intentional capitalization on standard lowercase English words (e.g. "Hello")
        displayText = raw;
      }

      const homo = BILINGUAL_HOMOGRAPHS[lower];
      const score = exact.freq - EN_BASELINE + illegalBonus;
      const alts = [displayText];
      if (homo && homo.en !== displayText) {
        alts.push(homo.en);
      }

      // Check close distance-1 neighbors just in case user wants alternatives
      const near = this.spellChecker.suggest(lower, 1);
      for (const cand of near) {
        if (alts.length >= 4) break;
        if (!alts.includes(cand.word)) alts.push(cand.word);
      }

      const secondScore =
        near.length > 1
          ? near[1].freq - EN_BASELINE - near[1].distance * TYPO_PENALTY_PER_EDIT + illegalBonus
          : score - 6.0;

      return {
        lang: 'en',
        totalScore: score,
        segments: [
          {
            raw,
            text: displayText,
            lang: 'en',
            alternatives: alts,
            score,
            secondScore,
            spaceBefore,
          },
        ],
        topTexts: alts.slice(0, 3),
      };
    }

    // 2. Live trailing English prefix while user is mid-word (e.g. "typescri", "gith")
    const isPrefix = this.spellChecker.isValidPrefix(lower);
    if (isTrailing && isPrefix) {
      const score = LIVE_PREFIX_SCORE + (illegalXiaohe ? 1.5 : 0);
      return {
        lang: 'en',
        totalScore: score,
        segments: [
          {
            raw,
            text: raw,
            lang: 'en',
            alternatives: [raw],
            score,
            secondScore: score - 3.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      };
    }

    // 3. SymSpell-style typo correction (edit distance <= 2)
    const suggestions = this.spellChecker.suggest(lower, 2);
    if (suggestions.length > 0) {
      const best = suggestions[0];
      const score =
        best.freq - EN_BASELINE - best.distance * TYPO_PENALTY_PER_EDIT + illegalBonus;
      const secondScore =
        suggestions.length > 1
          ? suggestions[1].freq -
            EN_BASELINE -
            suggestions[1].distance * TYPO_PENALTY_PER_EDIT +
            illegalBonus
          : score - 6.0;
      const alts = suggestions.slice(0, 5).map((s) => s.word);

      return {
        lang: 'en',
        totalScore: score,
        segments: [
          {
            raw,
            text: best.word,
            lang: 'en',
            alternatives: alts,
            score,
            secondScore,
            spaceBefore,
          },
        ],
        topTexts: alts.slice(0, 3),
      };
    }

    return null;
  }

  /**
   * Intra-token joint Viterbi DP for unspaced mixed Chinese + English streams
   * (e.g. "womfysreact" -> "我们用 React", "vegecodeyzbug" -> "这个 code 有 bug",
   * "womfysraectisgzlevggeui" -> "我们用 React 重构了整个是").
   */
  private solveMixedTokenHypothesis(word: WordItem): TokenHypothesis | null {
    const { raw, lower, spaceBefore, isTrailing } = word;
    const len = lower.length;
    if (len < 4 || len > 64) return null;

    interface MixedDpNode {
      score: number;
      prevPos: number;
      seg: SegmentDraft;
      hasZh: boolean;
      hasEn: boolean;
    }

    const dp: Array<MixedDpNode | null> = new Array(len + 1).fill(null);
    const INTRA_SWITCH_PENALTY = -1.6;
    const SHORT_EN_ACRONYMS = new Set(['ui', 'ai', 'pr', 'go', 'js', 'ts', 'db', 'os', 'io', 'ip', 'id', 'ok', 'ci', 'cd']);

    const tryRelax = (
      fromPos: number,
      toPos: number,
      seg: SegmentDraft,
      edgeScore: number
    ): void => {
      const prev = fromPos === 0 ? null : dp[fromPos];
      if (fromPos > 0 && !prev) return;

      let switchPen = 0;
      if (prev && prev.seg.lang !== seg.lang && prev.seg.lang !== 'raw' && seg.lang !== 'raw') {
        switchPen = INTRA_SWITCH_PENALTY;
      }
      const nextScore = (prev ? prev.score : 0) + edgeScore + switchPen;
      const existing = dp[toPos];
      if (!existing || nextScore > existing.score) {
        dp[toPos] = {
          score: nextScore,
          prevPos: fromPos,
          seg,
          hasZh: (prev?.hasZh ?? false) || seg.lang === 'zh',
          hasEn: (prev?.hasEn ?? false) || seg.lang === 'en',
        };
      }
    };

    for (let pos = 0; pos < len; pos++) {
      if (pos > 0 && !dp[pos]) continue;

      // 1. Chinese Xiaohe single char (len 2) and phrases (len 4..maxPhraseKeyLen)
      const maxZhEdge = Math.min(this.maxPhraseKeyLen, len - pos);
      for (let edgeLen = 2; edgeLen <= maxZhEdge; edgeLen += 2) {
        const sub = lower.slice(pos, pos + edgeLen);
        if (hasIllegalXiaohePair(sub)) break;

        if (edgeLen === 2) {
          const charCands = this.getZhCharCandidates(sub);
          if (charCands.length === 0) continue;
          const joinPenalty = pos > 0 ? -1.5 : 0;
          const edgeScore = charCands[0].score - CHAR_BASELINE + joinPenalty;
          const secondEdgeScore =
            charCands.length > 1
              ? charCands[1].score - CHAR_BASELINE + joinPenalty
              : edgeScore - 8.0;
          tryRelax(
            pos,
            pos + 2,
            {
              raw: raw.slice(pos, pos + 2),
              text: charCands[0].text,
              lang: 'zh',
              alternatives: charCands.slice(0, 6).map((c) => c.text),
              score: edgeScore,
              secondScore: secondEdgeScore,
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
        } else {
          const phraseCands = this.getZhPhraseCandidates(sub);
          if (phraseCands.length === 0) continue;
          const charCount = edgeLen / 2;
          const bonus = (charCount - 2) * MULTI_CHAR_BONUS;
          const edgeScore = phraseCands[0].score - PHRASE_BASELINE + bonus;
          const secondEdgeScore =
            phraseCands.length > 1
              ? phraseCands[1].score - PHRASE_BASELINE + bonus
              : edgeScore - 8.0;
          tryRelax(
            pos,
            pos + edgeLen,
            {
              raw: raw.slice(pos, pos + edgeLen),
              text: phraseCands[0].text,
              lang: 'zh',
              alternatives: phraseCands.slice(0, 6).map((c) => c.text),
              score: edgeScore,
              secondScore: secondEdgeScore,
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
        }
      }

      // 2. Embedded English word (len 3..16, or known 2-letter tech acronyms)
      const maxEnEdge = Math.min(16, len - pos);
      for (let edgeLen = 2; edgeLen <= maxEnEdge; edgeLen++) {
        // Avoid consuming the entire string (already covered by buildEnglishHypothesis)
        if (pos === 0 && edgeLen === len) continue;
        const sub = lower.slice(pos, pos + edgeLen);
        if (edgeLen === 2 && !SHORT_EN_ACRONYMS.has(sub)) continue;

        const exact = this.spellChecker.lookupExact(sub);
        if (exact) {
          // Guard against slicing ordinary Chinese syllables into noisy short English function words
          const illegalXiaohe = hasIllegalXiaohePair(sub);
          const isStrongEn =
            exact.isHotword ||
            illegalXiaohe ||
            edgeLen >= 4 ||
            (edgeLen === 3 && exact.freq >= 5.5) ||
            SHORT_EN_ACRONYMS.has(sub);
          if (!isStrongEn) continue;

          const illegalBonus = illegalXiaohe ? ILLEGAL_XIAOHE_EN_BONUS : 0;
          const lengthBonus = edgeLen >= 5 ? 1.8 : edgeLen === 4 ? 0.8 : 0;
          const edgeScore = exact.freq - EN_BASELINE + illegalBonus + lengthBonus;
          const sliceRaw = raw.slice(pos, pos + edgeLen);
          const displayText =
            !exact.isHotword && exact.word === exact.lower && sliceRaw !== sub
              ? sliceRaw
              : exact.word;

          tryRelax(
            pos,
            pos + edgeLen,
            {
              raw: sliceRaw,
              text: displayText,
              lang: 'en',
              alternatives: [displayText],
              score: edgeScore,
              secondScore: edgeScore - 5.0,
              spaceBefore: pos === 0 ? spaceBefore : false,
            },
            edgeScore
          );
          continue;
        }

        // Typo-corrected embedded English word (e.g. "raect" -> "React", "prosemiror" -> "ProseMirror")
        if (edgeLen >= 4 && hasIllegalXiaohePair(sub)) {
          const suggestions = this.spellChecker.suggest(sub, edgeLen >= 7 ? 2 : 1);
          if (suggestions.length > 0 && suggestions[0].word.length >= 4) {
            const best = suggestions[0];
            const edgeScore =
              best.freq -
              EN_BASELINE -
              best.distance * TYPO_PENALTY_PER_EDIT +
              ILLEGAL_XIAOHE_EN_BONUS +
              (edgeLen >= 5 ? 1.2 : 0.3);
            tryRelax(
              pos,
              pos + edgeLen,
              {
                raw: raw.slice(pos, pos + edgeLen),
                text: best.word,
                lang: 'en',
                alternatives: suggestions.slice(0, 4).map((s) => s.word),
                score: edgeScore,
                secondScore: edgeScore - 4.0,
                spaceBefore: pos === 0 ? spaceBefore : false,
              },
              edgeScore
            );
          }
        }
      }

      // 3. Live trailing English prefix or odd Xiaohe trailing key at end of token
      if (isTrailing && pos > 0) {
        const rem = len - pos;
        const tailLower = lower.slice(pos);
        const tailRaw = raw.slice(pos);
        if (rem === 1) {
          tryRelax(
            pos,
            len,
            {
              raw: tailRaw,
              text: tailRaw,
              lang: 'raw',
              alternatives: [tailRaw],
              score: TRAILING_RAW_PENALTY,
              secondScore: TRAILING_RAW_PENALTY - 5.0,
              spaceBefore: false,
            },
            TRAILING_RAW_PENALTY
          );
        } else if (rem <= 12 && this.spellChecker.isValidPrefix(tailLower)) {
          const prefixScore = LIVE_PREFIX_SCORE + (hasIllegalXiaohePair(tailLower) ? 1.5 : 0);
          tryRelax(
            pos,
            len,
            {
              raw: tailRaw,
              text: tailRaw,
              lang: 'en',
              alternatives: [tailRaw],
              score: prefixScore,
              secondScore: prefixScore - 3.0,
              spaceBefore: false,
            },
            prefixScore
          );
        }
      }
    }

    const endNode = dp[len];
    if (!endNode || !(endNode.hasZh && endNode.hasEn)) {
      return null;
    }

    const segments: SegmentDraft[] = [];
    let cursor = len;
    while (cursor > 0) {
      const node = dp[cursor];
      if (!node || node.prevPos < 0) return null;
      segments.push(node.seg);
      cursor = node.prevPos;
    }
    segments.reverse();

    return {
      lang: segments[segments.length - 1]?.lang ?? 'zh',
      totalScore: endNode.score,
      segments,
      topTexts: [segments.map((s) => s.text).join('')],
    };
  }

  private buildTokenHypotheses(word: WordItem): TokenHypothesis[] {
    const { raw, lower, spaceBefore } = word;

    // Non-ASCII or alphanumeric/symbol tokens stay raw (unless exact hotword like "next.js")
    if (!/^[a-zA-Z]+$/.test(raw)) {
      const exactNonAlpha = this.spellChecker.lookupExact(lower);
      if (exactNonAlpha) {
        return [
          {
            lang: 'en',
            totalScore: exactNonAlpha.freq - EN_BASELINE + 2.0,
            segments: [
              {
                raw,
                text: exactNonAlpha.word,
                lang: 'en',
                alternatives: [exactNonAlpha.word, raw],
                score: 5.0,
                secondScore: 0,
                spaceBefore,
              },
            ],
            topTexts: [exactNonAlpha.word],
          },
        ];
      }
      return [
        {
          lang: 'raw',
          totalScore: 0,
          segments: [
            {
              raw,
              text: raw,
              lang: 'raw',
              alternatives: [raw],
              score: 5.0,
              secondScore: 0,
              spaceBefore,
            },
          ],
          topTexts: [raw],
        },
      ];
    }

    const hypotheses: TokenHypothesis[] = [];
    const zhHyp = this.solveChineseHypothesis(word);
    if (zhHyp) {
      hypotheses.push(zhHyp);
    }

    const enHyp = this.buildEnglishHypothesis(word);
    if (enHyp) {
      hypotheses.push(enHyp);
    }

    if (!enHyp) {
      const mixedHyp = this.solveMixedTokenHypothesis(word);
      if (mixedHyp) {
        hypotheses.push(mixedHyp);
      }
    }

    if (hypotheses.length === 0) {
      const rawScore = raw.length === 1 ? TRAILING_RAW_PENALTY : UNMATCHED_RAW_SCORE;
      hypotheses.push({
        lang: 'raw',
        totalScore: rawScore,
        segments: [
          {
            raw,
            text: raw,
            lang: 'raw',
            alternatives: [raw],
            score: rawScore,
            secondScore: rawScore - 5.0,
            spaceBefore,
          },
        ],
        topTexts: [raw],
      });
    }

    return hypotheses;
  }

  private transitionScore(prevLang: SegmentLang, curLang: SegmentLang): number {
    if (prevLang === 'raw' || curLang === 'raw') return 0;
    if (prevLang === curLang) {
      return curLang === 'zh' ? ZH_SAME_LANG_BONUS : EN_SAME_LANG_BONUS;
    }
    return SWITCH_LANG_PENALTY;
  }

  decodeClause(tokens: ClauseToken[], options: DecodeOptions = {}): DecodedSegment[] {
    if (!tokens || tokens.length === 0) return [];

    const autoPunctuation = options.autoPunctuation ?? true;

    const wordItems: WordItem[] = [];
    const punctItems: PunctItem[] = [];
    let pendingSpace = false;

    // Identify index of final token to detect live trailing typing
    const lastTokenIndex = tokens.length - 1;

    for (let i = 0; i < tokens.length; i++) {
      const tok = tokens[i];
      if (!tok.raw) continue;
      if (tok.kind === 'space') {
        pendingSpace = true;
      } else if (tok.kind === 'word') {
        wordItems.push({
          tokenIndex: i,
          raw: tok.raw,
          lower: tok.raw.toLowerCase(),
          spaceBefore: pendingSpace,
          isTrailing: i === lastTokenIndex,
        });
        pendingSpace = false;
      } else if (tok.kind === 'punct') {
        punctItems.push({
          tokenIndex: i,
          raw: tok.raw,
          spaceBefore: pendingSpace,
        });
        pendingSpace = false;
      }
    }

    // Build per-word hypotheses
    const wordHypotheses: TokenHypothesis[][] = wordItems.map((w) =>
      this.buildTokenHypotheses(w)
    );

    // Clause-level Viterbi across wordItems
    const chosenHypotheses: TokenHypothesis[] = new Array(wordItems.length);
    const runnerUpEffectiveScores: number[] = new Array(wordItems.length).fill(-Infinity);

    if (wordItems.length > 0) {
      const scores: number[][] = [];
      const backPtrs: number[][] = [];

      for (let t = 0; t < wordItems.length; t++) {
        const hyps = wordHypotheses[t];
        const curScores = new Array<number>(hyps.length).fill(-Infinity);
        const curPrev = new Array<number>(hyps.length).fill(-1);

        if (t === 0) {
          for (let h = 0; h < hyps.length; h++) {
            curScores[h] = hyps[h].totalScore;
          }
        } else {
          const prevHyps = wordHypotheses[t - 1];
          const prevScores = scores[t - 1];
          for (let h = 0; h < hyps.length; h++) {
            for (let p = 0; p < prevHyps.length; p++) {
              const trans = this.transitionScore(prevHyps[p].lang, hyps[h].lang);
              const candidate = prevScores[p] + trans + hyps[h].totalScore;
              if (candidate > curScores[h]) {
                curScores[h] = candidate;
                curPrev[h] = p;
              }
            }
          }
        }
        scores.push(curScores);
        backPtrs.push(curPrev);
      }

      // Backtrack optimal sequence
      let bestLast = 0;
      const lastScores = scores[wordItems.length - 1];
      for (let h = 1; h < lastScores.length; h++) {
        if (lastScores[h] > lastScores[bestLast]) {
          bestLast = h;
        }
      }

      const chosenIdx = new Array<number>(wordItems.length);
      let curIdx = bestLast;
      for (let t = wordItems.length - 1; t >= 0; t--) {
        chosenIdx[t] = curIdx;
        chosenHypotheses[t] = wordHypotheses[t][curIdx];
        curIdx = backPtrs[t][curIdx];
      }

      // Compute runner-up hypothesis score conditioned on selected neighbor states for accurate margin
      for (let t = 0; t < wordItems.length; t++) {
        const hyps = wordHypotheses[t];
        if (hyps.length <= 1) continue;
        const winIdx = chosenIdx[t];
        let bestOther = -Infinity;
        for (let h = 0; h < hyps.length; h++) {
          if (h === winIdx) continue;
          let eff = hyps[h].totalScore - hyps[winIdx].totalScore;
          if (t > 0) {
            eff +=
              this.transitionScore(chosenHypotheses[t - 1].lang, hyps[h].lang) -
              this.transitionScore(chosenHypotheses[t - 1].lang, hyps[winIdx].lang);
          }
          if (t + 1 < wordItems.length) {
            eff +=
              this.transitionScore(hyps[h].lang, chosenHypotheses[t + 1].lang) -
              this.transitionScore(hyps[winIdx].lang, chosenHypotheses[t + 1].lang);
          }
          const otherAbs = chosenHypotheses[t].totalScore + eff;
          if (otherAbs > bestOther) bestOther = otherAbs;
        }
        runnerUpEffectiveScores[t] = bestOther;
      }
    }

    // Check if clause has any Chinese segment (determines punctuation localization)
    const hasZh = chosenHypotheses.some((h) => h.segments.some((s) => s.lang === 'zh'));

    // Merge word and punct items back into token order
    const decoded: DecodedSegment[] = [];
    let wPtr = 0;
    let pPtr = 0;
    let segCounter = 0;

    while (wPtr < wordItems.length || pPtr < punctItems.length) {
      const nextWordIdx = wPtr < wordItems.length ? wordItems[wPtr].tokenIndex : Infinity;
      const nextPunctIdx = pPtr < punctItems.length ? punctItems[pPtr].tokenIndex : Infinity;

      if (nextWordIdx < nextPunctIdx) {
        const chosen = chosenHypotheses[wPtr];
        const allHyps = wordHypotheses[wPtr];
        const runnerUpScore = runnerUpEffectiveScores[wPtr];

        for (let sIdx = 0; sIdx < chosen.segments.length; sIdx++) {
          const seg = chosen.segments[sIdx];
          const segLower = seg.raw.toLowerCase();
          const homo = BILINGUAL_HOMOGRAPHS[segLower];

          let margin = seg.score - seg.secondScore;
          if (chosen.segments.length === 1 && runnerUpScore > -Infinity) {
            const crossMargin = chosen.totalScore - runnerUpScore;
            if (crossMargin < margin) {
              margin = crossMargin;
            }
          }

          const crossAlts: string[] = [];
          if (chosen.segments.length === 1) {
            for (const hyp of allHyps) {
              if (hyp === chosen) continue;
              for (const t of hyp.topTexts) {
                crossAlts.push(t);
              }
            }
          }

          const mergedAlts = [
            ...seg.alternatives.slice(0, 2),
            ...crossAlts,
            ...(homo ? [homo.en, ...homo.zh] : []),
            ...seg.alternatives.slice(2),
          ];

          const finalAlts = ensureRawFallback(mergedAlts, seg.raw);
          const isUncertain =
            margin < MARGIN_UNCERTAIN_THRESHOLD || Boolean(homo);

          decoded.push({
            id: `seg-${segCounter++}`,
            raw: seg.raw,
            text: seg.text,
            lang: seg.lang,
            alternatives: finalAlts,
            selectedIndex: 0,
            confidence: clampConfidence(Math.max(0, margin)),
            uncertain: isUncertain,
            userLocked: false,
            spaceBefore: seg.spaceBefore,
          });
        }
        wPtr++;
      } else {
        const pItem = punctItems[pPtr];
        const mapped = CHINESE_PUNCTUATION_MAP[pItem.raw];
        // Keep ASCII dot/colon when glued between Latin/numeric tokens (e.g. "Next.js", "v1.0", "12:30")
        const prevToken = pItem.tokenIndex > 0 ? tokens[pItem.tokenIndex - 1] : null;
        const nextToken =
          pItem.tokenIndex + 1 < tokens.length ? tokens[pItem.tokenIndex + 1] : null;
        const prevDecodedLang = wPtr > 0 ? chosenHypotheses[wPtr - 1]?.lang : null;
        const nextDecodedLang =
          wPtr < chosenHypotheses.length ? chosenHypotheses[wPtr]?.lang : null;
        const isGluedAscii =
          (pItem.raw === '.' || pItem.raw === ':') &&
          !pItem.spaceBefore &&
          prevToken?.kind === 'word' &&
          nextToken?.kind === 'word' &&
          prevDecodedLang !== 'zh' &&
          nextDecodedLang !== 'zh' &&
          /^[a-z0-9]+$/i.test(prevToken.raw) &&
          /^[a-z0-9]+$/i.test(nextToken.raw);

        const useZhPunct = autoPunctuation && hasZh && Boolean(mapped) && !isGluedAscii;
        const text = useZhPunct && mapped ? mapped : pItem.raw;
        const alts = mapped
          ? text === mapped
            ? [mapped, pItem.raw]
            : [pItem.raw, mapped]
          : [pItem.raw];

        decoded.push({
          id: `seg-${segCounter++}`,
          raw: pItem.raw,
          text,
          lang: 'punct',
          alternatives: alts,
          selectedIndex: 0,
          confidence: 0.99,
          uncertain: false,
          userLocked: false,
          spaceBefore: pItem.spaceBefore,
        });
        pPtr++;
      }
    }

    return decoded;
  }
}

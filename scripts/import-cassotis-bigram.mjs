#!/usr/bin/env node
/**
 * Builds VoidInput's compact Simplified Chinese statistical language model assets from
 * open-source Cassotis IME datasets (`shenmin/cassotis-lexicon`, CC-BY-SA-4.0, derived
 * from 120M+ chars of FineWeb-Edu-Chinese, Ultra-FineWeb, and Chinese Wikipedia):
 *
 *   1. `src/data/zh-modern-words.tsv.gz`:
 *      Modern 2-4 char Simplified Chinese word frequency table (`<word>\t<logFreq100>`)
 *      used by `scripts/build-lexicon.mjs` to modernize outdated book frequencies
 *      (e.g. 账号, 登录 > 登陆, 连接 > 链接) and add missing everyday/tech words
 *      (e.g. 本周, 回滚, 限流, 击穿, 根目录, 跑通, 写错).
 *
 *   2. `src/data/zh-bigram.tsv.gz`:
 *      Grouped statistical bigram + BOS table embedded into `lexicon.generated.json`:
 *        Section 1 (Word transitions):  <w1>\t<w2>:<tenths>,<w3>:<tenths>,...
 *        Separator:                     \x01
 *        Section 2 (Char-pair PMI):     <c1>\t<c2>:<tenths>,<c3>:<tenths>,...
 *        Separator:                     \x01
 *        Section 3 (Sentence-start BOS): <ch>:<tenths>,<ch>:<tenths>,...
 *
 * Usage:
 *   node scripts/import-cassotis-bigram.mjs <path-to-cassotis-dir>
 */

import { createReadStream, existsSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const LEXICON_PATH = resolve(ROOT_DIR, 'src/data/lexicon.generated.json');
const BIGRAM_OUT_PATH = resolve(ROOT_DIR, 'src/data/zh-bigram.tsv.gz');
const MODERN_WORDS_OUT_PATH = resolve(ROOT_DIR, 'src/data/zh-modern-words.tsv.gz');

// Word-pair transition thresholds (keeps ~340k high-signal collocations in ~3.9 MB raw / ~1.6 MB gz)
const MIN_WORD_SCORE_COMMON = 405; // Captures 登录|账号 (419), 收到|消息 (410), 如实|反映 (434), 运行|得 (432), 请|确保 (441)
const MIN_WORD_SCORE_GENERAL = 472; // Higher threshold for rarer proper-noun pairs
const COMMON_TERM_FREQ_FLOOR = 7.4; // Natural-log frequency floor for common words/chars (includes 如实, 账号, 登录)
const MAX_WORD_SCORE = 520;

// Char-pair PMI thresholds
const MIN_CHAR_POS_PMI = 0.85;
const MAX_CHAR_POS_PMI = 3.2;
const MAX_CHAR_NEG_PMI = -1.45;
const MIN_CHAR_NEG_PMI = -1.8;
const TOP_NEG_LEFT_UNI_FLOOR = -8000;

// Modern word frequency thresholds (score = round(100 * log10(1 + occurrences)))
// Require strong modern evidence (general + conversation, or high general >= 340) so obscure
// Wikipedia districts/counties (e.g. 盐田区, 岗巴) and archaic reduplications (重重) never pollute Xiaohe codes.
const MIN_MODERN_NEW_WORD_GEN = 260;
const MIN_MODERN_NEW_WORD_CONV = 135;
const MIN_MODERN_NEW_WORD_HIGH_GEN = 345;
const MIN_MODERN_EXISTING_WORD_SCORE = 320; // Only modernize genuinely frequent outdated words (e.g. 账号=471, 登录=472)

const PLACE_SUFFIX_CHARS = new Set(['区', '县', '省', '市', '镇', '村', '乡', '州', '盟', '旗', '岛', '港', '湾']);

// Function words / pronouns whose compositional 2-char fragments (e.g. 我也, 你的, 都是, 也是)
// should NOT be newly added as monolithic phrases (they segment much better with bigram LM).
const NOISY_BOUNDARY_CHARS = new Set([
  '我', '你', '他', '她', '它', '的', '了', '是', '在', '有', '不', '也', '都', '就',
  '这', '那', '吧', '呢', '吗', '啊', '呀', '哦', '嗯', '给', '把', '被', '和', '与',
  '或', '而', '但', '却', '又', '再', '还', '很', '太', '更', '最', '没', '别', '要',
]);

function isPureCjk(s) {
  if (!s) return false;
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    if (code < 0x4e00 || code > 0x9fff) return false;
  }
  return true;
}

/** Convert Cassotis `100 * log10(1 + count)` into VoidInput's natural-log phrase scale (~4.5..13.8). */
function cassotisScoreToVoidInputLogFreq(score) {
  return Math.max(3.5, Math.min(13.8, score * 0.02302585 - 1.4));
}

async function main() {
  const srcDir = process.argv[2];
  if (!srcDir) {
    console.error('Usage: node scripts/import-cassotis-bigram.mjs <cassotis-dir>');
    process.exit(1);
  }
  const transPath = resolve(srcDir, 'dict_lm_transition_sc.txt');
  const charLmPath = resolve(srcDir, 'dict_char_lm_sc.txt');
  const wordFreqPath = resolve(srcDir, 'dict_word_frequency_sc.txt');
  const convFreqPath = resolve(srcDir, 'dict_conversation_frequency_sc.txt');
  if (!existsSync(transPath) || !existsSync(charLmPath) || !existsSync(wordFreqPath)) {
    console.error(`Missing required Cassotis files in ${srcDir}`);
    process.exit(1);
  }
  if (!existsSync(LEXICON_PATH)) {
    console.error(`Missing ${LEXICON_PATH}. Run "npm run build:dict" first.`);
    process.exit(1);
  }

  const lexicon = JSON.parse(readFileSync(LEXICON_PATH, 'utf8'));
  const validChars = new Set();
  /** @type {Map<string, number>} */
  const termFreq = new Map();
  const existingPhrases = new Set();
  for (const arr of Object.values(lexicon.chars)) {
    for (const [ch, freq] of arr) {
      validChars.add(ch);
      if (freq > (termFreq.get(ch) ?? -1)) termFreq.set(ch, freq);
    }
  }
  for (const arr of Object.values(lexicon.phrases)) {
    for (const [ph, freq] of arr) {
      existingPhrases.add(ph);
      if (freq > (termFreq.get(ph) ?? -1)) termFreq.set(ph, freq);
    }
  }

  // 0. Load optional conversation word frequencies (gives colloquial everyday weighting, e.g. 回复 > 恢复)
  /** @type {Map<string, number>} */
  const convScores = new Map();
  if (existsSync(convFreqPath)) {
    const rl = createInterface({ input: createReadStream(convFreqPath, 'utf8'), crlfDelay: Infinity });
    for await (const line of rl) {
      if (!line || line.startsWith('#')) continue;
      const parts = line.split('\t');
      if (parts.length < 2) continue;
      const w = parts[0];
      const sc = Number(parts[1]);
      if (Number.isFinite(sc) && w.length >= 2 && w.length <= 4) {
        convScores.set(w, sc);
      }
    }
  }

  // 1. Distill modern Simplified Chinese word frequencies (safe existing lifts + selective clean new words)
  const modernRows = [];
  let updatedExistingCount = 0;
  let addedNewCount = 0;
  {
    const rl = createInterface({ input: createReadStream(wordFreqPath, 'utf8'), crlfDelay: Infinity });
    for await (const line of rl) {
      if (!line || line.startsWith('#')) continue;
      const parts = line.split('\t');
      if (parts.length < 2) continue;
      const word = parts[0];
      const genSc = Number(parts[1]);
      if (!Number.isFinite(genSc)) continue;
      if (word.length < 2 || word.length > 4 || !isPureCjk(word)) continue;
      let allCharsValid = true;
      for (const ch of word) {
        if (!validChars.has(ch)) {
          allCharsValid = false;
          break;
        }
      }
      if (!allCharsValid) continue;

      const convSc = convScores.get(word);
      const effectiveSc = convSc !== undefined
        ? Math.max(genSc, 0.55 * genSc + 0.45 * Math.min(650, convSc + 85))
        : genSc;

      const logFreq = cassotisScoreToVoidInputLogFreq(effectiveSc);
      const isExisting = existingPhrases.has(word);
      if (isExisting) {
        if (effectiveSc >= MIN_MODERN_EXISTING_WORD_SCORE) {
          modernRows.push([word, Math.round(logFreq * 100), 1]);
          if (logFreq > (termFreq.get(word) ?? 0)) termFreq.set(word, logFreq);
          updatedExistingCount++;
        }
      } else {
        // Skip noisy 2-char function-word fragments, AA reduplications (e.g. 重重), and Wikipedia admin regions (e.g. 盐田区)
        if (word.length === 2 && word[0] === word[1]) continue;
        if (word.length === 2 && (NOISY_BOUNDARY_CHARS.has(word[0]) || NOISY_BOUNDARY_CHARS.has(word[1]))) {
          continue;
        }
        if (word.length >= 3 && PLACE_SUFFIX_CHARS.has(word[word.length - 1])) continue;
        const passesNew =
          (genSc >= MIN_MODERN_NEW_WORD_GEN && convSc !== undefined && convSc >= MIN_MODERN_NEW_WORD_CONV) ||
          genSc >= MIN_MODERN_NEW_WORD_HIGH_GEN;
        if (!passesNew) continue;
        modernRows.push([word, Math.round(logFreq * 100), 0]);
        termFreq.set(word, logFreq);
        addedNewCount++;
      }
    }
  }
  modernRows.sort((a, b) => a[0].localeCompare(b[0]));
  const modernRaw = modernRows.map(([w, f, ex]) => `${w}\t${f}\t${ex}`).join('\n');
  writeFileSync(MODERN_WORDS_OUT_PATH, gzipSync(Buffer.from(modernRaw, 'utf8'), { level: 9 }));
  console.log(
    `[import-bigram] Wrote ${MODERN_WORDS_OUT_PATH}: ${updatedExistingCount} freq updates + ${addedNewCount} new modern words | ` +
      `gz=${(statSync(MODERN_WORDS_OUT_PATH).size / 1024).toFixed(1)} KB`
  );

  // 2. Parse word-pair transitions (dict_lm_transition_sc.txt)
  /** @type {Map<string, Map<string, number>>} */
  const wordGroups = new Map();
  let wordPairCount = 0;
  {
    const rl = createInterface({ input: createReadStream(transPath, 'utf8'), crlfDelay: Infinity });
    for await (const line of rl) {
      const parts = line.split('\t');
      if (parts.length !== 3) continue;
      const sc = Number(parts[2]);
      if (!Number.isFinite(sc) || sc < MIN_WORD_SCORE_COMMON) continue;
      const seq = parts[1].split('|');
      if (seq.length !== 2) continue;
      const [w1, w2] = seq;
      if (!isPureCjk(w1) || !isPureCjk(w2)) continue;
      const f1 = termFreq.get(w1);
      const f2 = termFreq.get(w2);
      if (f1 === undefined || f2 === undefined) continue;
      const bothCommon = f1 >= COMMON_TERM_FREQ_FLOOR && f2 >= COMMON_TERM_FREQ_FLOOR;
      if (!bothCommon && sc < MIN_WORD_SCORE_GENERAL) continue;

      // Map 395..520 -> tenths 8..26 (+0.8 .. +2.6 natural-log transition bonus)
      const norm = Math.max(0, Math.min(1, (sc - MIN_WORD_SCORE_COMMON) / (MAX_WORD_SCORE - MIN_WORD_SCORE_COMMON)));
      const tenths = Math.round(8 + norm * 18);

      let inner = wordGroups.get(w1);
      if (!inner) {
        inner = new Map();
        wordGroups.set(w1, inner);
      }
      const prev = inner.get(w2) ?? 0;
      if (tenths > prev) {
        if (prev === 0) wordPairCount++;
        inner.set(w2, tenths);
      }
    }
  }

  // 3. Parse char-level unigrams, bigrams (PMI), and BOS (\x02) priors (dict_char_lm_sc.txt)
  /** @type {Map<string, number>} */
  const charUni = new Map();
  /** @type {Map<string, number>} */
  const charBosRaw = new Map();
  /** @type {Map<string, Map<string, number>>} */
  const charGroups = new Map();
  let charPosCount = 0;
  let charNegCount = 0;
  {
    const rl = createInterface({ input: createReadStream(charLmPath, 'utf8'), crlfDelay: Infinity });
    let firstLine = true;
    for await (const line of rl) {
      if (firstLine) {
        firstLine = false;
        continue;
      }
      const parts = line.split('\t');
      if (parts.length < 2) continue;
      const ng = parts[0];
      const sc = Number(parts[1]);
      if (!Number.isFinite(sc)) continue;
      if (ng.length === 1) {
        charUni.set(ng, sc);
      } else if (ng.length === 2) {
        const c1 = ng[0];
        const c2 = ng[1];
        if (c1 === '\x02') {
          if (validChars.has(c2)) {
            charBosRaw.set(c2, sc);
          }
          continue;
        }
        if (!validChars.has(c1) || !validChars.has(c2)) continue;
        const u2 = charUni.get(c2);
        if (u2 === undefined) continue;
        const pmi = (sc - u2) / 1000;
        let tenths = 0;
        if (pmi >= MIN_CHAR_POS_PMI) {
          tenths = Math.round(Math.min(MAX_CHAR_POS_PMI, pmi) * 10);
          charPosCount++;
        } else if (pmi <= MAX_CHAR_NEG_PMI) {
          const u1 = charUni.get(c1);
          if (u1 !== undefined && u1 >= TOP_NEG_LEFT_UNI_FLOOR) {
            tenths = Math.round(Math.max(MIN_CHAR_NEG_PMI, pmi) * 10);
            charNegCount++;
          } else {
            continue;
          }
        } else {
          continue;
        }
        if (tenths === 0) continue;
        let inner = charGroups.get(c1);
        if (!inner) {
          inner = new Map();
          charGroups.set(c1, inner);
        }
        inner.set(c2, tenths);
      }
    }
  }

  // Build non-positive BOS penalties strictly for high-frequency non-sentence-initial chars
  // (e.g. 情, 些, 吧, 着, 的, 得, 地, 了, 子, 告, 吗, 呢) so strong starters (请, 写, 把, 这, 高)
  // win at sentence start without inflating Chinese over English or penalizing content chars like 错 below 措.
  /** @type {Array<[string, number]>} */
  const bosEntries = [];
  for (const [ch, u2] of charUni.entries()) {
    if (!validChars.has(ch) || u2 < -7750) continue;
    const bosSc = charBosRaw.get(ch);
    if (bosSc === undefined) {
      // High-frequency char completely absent at sentence start (e.g. 些, 吧, 吗, 呢)
      bosEntries.push([ch, -16]);
    } else {
      const rawLift = (bosSc - u2) / 1000;
      if (rawLift <= 8.65) {
        const penalty = Math.max(-1.8, Math.min(-0.4, rawLift - 9.2));
        bosEntries.push([ch, Math.round(penalty * 10)]);
      }
    }
  }

  // 4. Serialize deterministically
  const outLines = [];
  const sortedW1 = [...wordGroups.keys()].sort();
  for (const w1 of sortedW1) {
    const inner = wordGroups.get(w1);
    const items = [...inner.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([w2, s]) => `${w2}:${s}`)
      .join(',');
    outLines.push(`${w1}\t${items}`);
  }
  outLines.push('\x01');
  const sortedC1 = [...charGroups.keys()].sort();
  for (const c1 of sortedC1) {
    const inner = charGroups.get(c1);
    const items = [...inner.entries()]
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([c2, s]) => `${c2}:${s}`)
      .join(',');
    outLines.push(`${c1}\t${items}`);
  }
  outLines.push('\x01');
  bosEntries.sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  outLines.push(bosEntries.map(([ch, s]) => `${ch}:${s}`).join(','));

  const rawText = outLines.join('\n');
  const gzBuf = gzipSync(Buffer.from(rawText, 'utf8'), { level: 9 });
  writeFileSync(BIGRAM_OUT_PATH, gzBuf);

  const rawMb = (Buffer.byteLength(rawText, 'utf8') / (1024 * 1024)).toFixed(2);
  const gzMb = (statSync(BIGRAM_OUT_PATH).size / (1024 * 1024)).toFixed(2);
  console.log(
    `[import-bigram] Wrote ${BIGRAM_OUT_PATH}: ${wordPairCount} word bigrams (${sortedW1.length} groups) + ` +
      `${charPosCount} pos / ${charNegCount} neg char PMI bigrams (${sortedC1.length} groups) + ` +
      `${bosEntries.length} BOS priors | raw=${rawMb} MB, gz=${gzMb} MB`
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

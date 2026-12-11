import type { SegmentLang, VoidInputSettings } from './types';

export const STORAGE_KEY_SETTINGS = 'voidinput:settings:v1';
export const STORAGE_KEY_SITE_STATES = 'voidinput:siteStates:v1';
export const STORAGE_KEY_USER_LEXICON = 'voidinput:userLexicon:v1';

export const DEFAULT_SETTINGS: VoidInputSettings = {
  defaultActive: true,
  toggleHotkey: 'ctrl-space',
  secondaryHotkey: 'alt-shift-v',
  reselectHotkey: 'Shift',
  caretIndicatorStyle: 'pill-dot',
  autoSpaceCjkLatin: true,
  autoPunctuation: true,
  aiBackend: 'auto',
  openjevUrl: 'http://127.0.0.1:8765',
  openjevModel: 'openjev-local',
  openjevMinConfidence: 0.55,
  ollamaUrl: 'http://127.0.0.1:11434',
  ollamaModel: 'qwen2.5:0.5b',
  rescoreDelayMs: 150,
  customHotwords: [],
};

export const CHINESE_PUNCTUATION_MAP: Record<string, string> = {
  ',': '，',
  '.': '。',
  '?': '？',
  '!': '！',
  ';': '；',
  ':': '：',
  '(': '（',
  ')': '）',
  '<': '《',
  '>': '》',
  '\\': '、',
};

export const ZH_TO_ASCII_PUNCTUATION_MAP: Record<string, string> = Object.fromEntries(
  Object.entries(CHINESE_PUNCTUATION_MAP).map(([ascii, zh]) => [zh, ascii])
);

/**
 * Common file extensions and TLDs immediately glued after `.` (strictly excluding `de`, `me`
 * which frequently begin Chinese words `的`/`么`). Used for dynamic glued `.` reversal & decoding.
 */
export const ASCII_DOT_SUFFIXES: ReadonlySet<string> = new Set([
  'py', 'ts', 'tsx', 'js', 'jsx', 'mjs', 'cjs', 'mts', 'cts',
  'json', 'jsonl', 'md', 'mdx', 'rs', 'sh', 'bash', 'zsh',
  'cpp', 'cc', 'hpp', 'cs', 'kt', 'rb', 'php', 'vue',
  'css', 'scss', 'html', 'htm', 'xml', 'yaml', 'yml', 'toml',
  'ini', 'cfg', 'conf', 'env', 'sql', 'csv', 'txt', 'log',
  'pb', 'proto', 'wasm', 'lock', 'go', 'java',
  'png', 'jpg', 'jpeg', 'gif', 'svg', 'webp', 'pdf', 'zip', 'tar', 'gz',
  'com', 'org', 'net', 'io', 'dev', 'app', 'edu', 'gov',
]);

/**
 * Extensions / TLDs recognized at the tail of an existing dotted filename/domain
 * (e.g. `src/core/decoder.ts.` -> sentence-final period converts to `。`).
 */
export const KNOWN_FILE_EXTENSIONS: ReadonlySet<string> = new Set([
  ...ASCII_DOT_SUFFIXES,
  'c', 'h', 'hh', 'cxx', 'hxx', 'swift', 'scala', 'r', 'lua', 'pl',
]);

/**
 * Known high-collision bilingual homographs between English words and Xiaohe Shuangpin codes.
 * Layer 1 marks these uncertain so Layer 2 (context/SLM) resolves them bidirectionally.
 */
export const BILINGUAL_HOMOGRAPHS: Record<string, { en: string; zh: string[] }> = {
  name: { en: 'name', zh: ['那么', '那没'] },
  code: { en: 'code', zh: ['错的', '措辞'] },
  like: { en: 'like', zh: ['立刻', '理科', '利克'] },
  data: { en: 'data', zh: ['打他', '大塔'] },
  side: { en: 'side', zh: ['似的', '死的'] },
  done: { en: 'done', zh: ['多呢'] },
  line: { en: 'line', zh: ['里呢', '理呢'] },
  time: { en: 'time', zh: ['提么'] },
  made: { en: 'made', zh: ['吗的', '码的'] },
  mode: { en: 'mode', zh: ['摸的', '磨的'] },
  node: { en: 'node', zh: ['诺的'] },
  page: { en: 'page', zh: ['怕个', '爬个'] },
  path: { en: 'path', zh: ['怕烫'] },
  role: { en: 'role', zh: ['弱了', '若了'] },
  rule: { en: 'rule', zh: ['入了', '如了'] },
  sale: { en: 'sale', zh: ['撒了', '洒了'] },
  ui: { en: 'UI', zh: ['是', '时', '事', '使'] },
  ai: { en: 'AI', zh: ['爱', '矮'] },
  go: { en: 'Go', zh: ['过', '国', '果'] },
  do: { en: 'do', zh: ['多', '朵'] },
  he: { en: 'he', zh: ['和', '合', '何', '喝'] },
  me: { en: 'me', zh: ['么'] },
  no: { en: 'no', zh: ['诺'] },
  so: { en: 'so', zh: ['所', '锁'] },
  to: { en: 'to', zh: ['拖', '托'] },
};

export const AI_SETTLED_CONFIDENCE_THRESHOLD = 0.85;
export const AI_UNCERTAIN_CLEAR_CONFIDENCE_THRESHOLD = 0.75;
export const AI_HYSTERESIS_MIN_CONFIDENCE = 0.65;
export const AI_HYSTERESIS_MARGIN = 0.12;

export interface AiSettledCheckableSegment {
  userLocked: boolean;
  uncertain?: boolean;
  aiPass2Verified?: boolean;
  aiConfidence?: number;
  aiHadRightContext?: boolean;
  aiRightContextLen?: number;
}

/**
 * Count non-punctuation, non-raw characters strictly to the right of `segIndex`.
 */
export function countRightNonPunctChars(
  segments: ReadonlyArray<{ lang: SegmentLang; text: string }>,
  segIndex: number
): number {
  let count = 0;
  for (let i = segIndex + 1; i < segments.length; i++) {
    const s = segments[i];
    if (s.lang === 'punct' || s.lang === 'raw') continue;
    const trimmed = s.text.trim();
    if (!trimmed) continue;
    count += [...trimmed].length;
  }
  return count;
}

/**
 * A segment is settled once Pass-2 OpenJev evaluated it at >= 0.85 confidence with
 * at least 2 non-punct right-hand characters and the right-hand context has not grown
 * since that evaluation.
 */
export function isSettledAiSegment(
  seg: AiSettledCheckableSegment,
  segIndex: number,
  totalSegments: number,
  segments?: ReadonlyArray<{ lang: SegmentLang; text: string }>
): boolean {
  if (seg.userLocked) return false;
  if (seg.aiPass2Verified !== true) return false;
  if ((seg.aiConfidence ?? 0) < AI_SETTLED_CONFIDENCE_THRESHOLD) return false;
  if (seg.aiHadRightContext !== true) return false;
  if (segIndex >= totalSegments - 1) return false;

  const prevRightLen = seg.aiRightContextLen;
  if (prevRightLen === undefined) {
    if (segments) {
      return countRightNonPunctChars(segments, segIndex) >= 2;
    }
    return true;
  }
  if (prevRightLen < 2) return false;
  if (segments) {
    const currentRightChars = countRightNonPunctChars(segments, segIndex);
    if (currentRightChars < 2) return false;
    const wellAnchored =
      !seg.uncertain &&
      (seg.aiConfidence ?? 0) >= 0.90 &&
      prevRightLen >= 5;
    if (!wellAnchored && currentRightChars > prevRightLen) {
      return false;
    }
  }
  return true;
}

export interface CasingCheckableSegment {
  lang: SegmentLang;
  raw: string;
  alternatives: string[];
}

/**
 * Returns true when `raw` should participate in bidirectional bilingual-homograph
 * disambiguation. Tokens with explicit Shift uppercase (`UI`, `AI`, `DP`, `Go`, `Code`)
 * are intentional English/acronyms and never invoke Chinese homograph alternatives.
 */
export function isBilingualHomographRaw(raw: string): boolean {
  if (!raw || (raw.length >= 2 && /[A-Z]/.test(raw))) return false;
  return Boolean(BILINGUAL_HOMOGRAPHS[raw.toLowerCase()]);
}

/**
 * True when an English segment's only alternatives are case variants of `raw`
 * (and not a known bilingual homograph). Casing-only ambiguity stays silent to
 * dotted underlines, auto-popups, and generative SLMs, while remaining open to
 * OpenJev Pass 2 and explicit Shift reselection.
 */
export function isCasingOnlyEnSegment(seg: CasingCheckableSegment): boolean {
  return (
    seg.lang === 'en' &&
    !isBilingualHomographRaw(seg.raw) &&
    seg.alternatives.length >= 2 &&
    seg.alternatives.every((a) => a.toLowerCase() === seg.raw.toLowerCase())
  );
}

import type { VoidInputSettings } from './types';

export const STORAGE_KEY_SETTINGS = 'voidinput:settings:v1';
export const STORAGE_KEY_SITE_STATES = 'voidinput:siteStates:v1';
export const STORAGE_KEY_USER_LEXICON = 'voidinput:userLexicon:v1';

export const DEFAULT_SETTINGS: VoidInputSettings = {
  defaultActive: true,
  toggleHotkey: 'shift-tap',
  secondaryHotkey: 'alt-shift-v',
  reselectHotkey: 'Ctrl+Space',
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

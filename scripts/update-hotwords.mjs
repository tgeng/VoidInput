import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
import { pinyin, convert } from 'pinyin-pro';
import { getShuangpinAdapter } from '../src/core/shuangpin.ts';

const require = createRequire(import.meta.url);
const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const OUTPUT_PATH = resolve(ROOT_DIR, 'data/hotwords-latest.json');

const XIAOHE_ADAPTER = getShuangpinAdapter('xiaohe');
const MAX_ZH_ENTRIES = 1200;
const MAX_EN_ENTRIES = 500;
const DAILY_DECAY = 0.93;
const MIN_RETAIN_SCORE = 0.45;
const USER_AGENT = 'VoidInput-HotwordsBot/1.0 (+https://github.com/tgeng/VoidInput)';

// Curated evergreen tech/AI/contemporary terms seeded with modest baseline floor so first bootstrap
// is immediately useful even before multiple days of rolling decay accumulate.
const SEED_ZH_TERMS = [
  '深度求索', '宇树科技', '黑神话', '豆包', '千问', '小红书', '哔哩哔哩',
  '大模型', '智能体', '具身智能', '人形机器人', '低空经济', '鸿蒙', '小米汽车',
  '哪吒', '泡泡玛特', '胖东来', '蜜雪冰城', '霸王茶姬', '瑞幸咖啡',
];

const SEED_EN_TERMS = [
  'DeepSeek', 'OpenAI', 'ChatGPT', 'Claude', 'Gemini', 'Anthropic', 'Qwen',
  'Cursor', 'Windsurf', 'Copilot', 'Perplexity', 'Midjourney', 'Sora',
  'Nvidia', 'Apple', 'Pixel', 'iPhone', 'Android', 'HarmonyOS', 'Switch2',
  'GitHub', 'HuggingFace', 'Ollama', 'llama.cpp', 'TypeScript', 'Kotlin',
];

const WIKI_BLOCKLIST_PREFIXES = [
  'Main_Page', 'Special:', 'Wikipedia:', 'Portal:', 'Help:', 'File:', 'Category:',
  'Template:', 'Talk:', 'User:', 'MediaWiki:', 'Draft:', 'Module:', 'TimedText:',
  '首页', '首頁', '维基百科', '維基百科', '特殊:', '分类:', '分類:', '模板:', '帮助:', '幫助:',
  '讨论:', '討論:', '文件:', '档案:', '檔案:', '专题:', '專題:',
];

const ZH_NOISE_SUBSTRINGS = [
  '回应', '曝光', '官方', '通报', '最新', '视频', '直播', '热搜', '事件', '列表',
  '为什么', '怎么', '如何', '到底', '疑似', '网友', '警方', '宣布', '正式', '公布',
  '发布', '消息', '去世', '逝世', '年', '月', '日', '首页', '维基', '百科', '天气',
  '查询', '下载', '官网', '登录', '入口', '时间', '地址', '电话', '结果', '原因',
];

const EN_STOPWORDS = new Set([
  'the', 'and', 'for', 'with', 'from', 'that', 'this', 'what', 'when', 'where',
  'who', 'why', 'how', 'new', 'top', 'best', 'free', 'live', 'news', 'today',
  'search', 'home', 'page', 'main', 'index', 'list', 'deaths', 'google', 'youtube',
  'facebook', 'twitter', 'instagram', 'wikipedia', 'wiki', 'porn', 'xxx', 'sex',
  'adult', 'nude', 'nsfw', 'weather', 'translate', 'maps', 'login', 'signin',
]);

function round2(n) {
  return Math.round(n * 100) / 100;
}

function buildTradToSimpConverter() {
  const chineseLexicon = require('chinese-lexicon');
  const entries = chineseLexicon.allEntries || chineseLexicon.default?.allEntries || [];
  const phraseMap = new Map();
  const charMap = new Map();
  for (const entry of entries) {
    const trad = entry?.trad;
    const simp = entry?.simp;
    if (!trad || !simp || trad === simp) continue;
    if (trad.length === 1 && simp.length === 1) {
      if (!charMap.has(trad)) charMap.set(trad, simp);
    } else if (trad.length === simp.length && trad.length <= 8) {
      if (!phraseMap.has(trad)) phraseMap.set(trad, simp);
    }
  }
  // High-frequency Traditional chars with unambiguous Simplified forms
  const overrides = [
    ['臺', '台'], ['檯', '台'], ['颱', '台'], ['裏', '里'], ['裡', '里'],
    ['麼', '么'], ['為', '为'], ['後', '后'], ['發', '发'], ['髮', '发'],
    ['萬', '万'], ['與', '与'], ['專', '专'], ['業', '业'], ['東', '东'],
    ['兩', '两'], ['嚴', '严'], ['個', '个'], ['臨', '临'], ['舉', '举'],
    ['義', '义'], ['樂', '乐'], ['習', '习'], ['書', '书'], ['買', '买'],
    ['亂', '乱'], ['亞', '亚'], ['產', '产'], ['親', '亲'], ['億', '亿'],
    ['僅', '仅'], ['從', '从'], ['優', '优'], ['會', '会'], ['傳', '传'],
    ['體', '体'], ['來', '来'], ['們', '们'], ['價', '价'], ['眾', '众'],
    ['點', '点'], ['網', '网'], ['電', '电'], ['腦', '脑'], ['車', '车'],
    ['國', '国'], ['圖', '图'], ['時', '时'], ['機', '机'], ['開', '开'],
    ['關', '关'], ['問', '问'], ['題', '题'], ['說', '说'], ['語', '语'],
    ['學', '学'], ['實', '实'], ['對', '对'], ['這', '这'], ['進', '进'],
    ['過', '过'], ['還', '还'], ['長', '长'], ['門', '门'], ['間', '间'],
    ['雙', '双'], ['雲', '云'], ['韓', '韩'], ['馬', '马'], ['龍', '龙'],
  ];
  for (const [t, s] of overrides) {
    charMap.set(t, s);
  }
  return (text) => {
    if (!text) return '';
    if (phraseMap.has(text)) return phraseMap.get(text);
    let out = '';
    for (const ch of text) {
      out += charMap.get(ch) ?? ch;
    }
    return out;
  };
}

function phraseToXiaoheCode(phrase) {
  const chars = Array.from(phrase);
  if (chars.length < 2 || chars.length > 5) return null;
  if (!chars.every((c) => /^[\u4e00-\u9fff]$/.test(c))) return null;
  const rawSyllables = pinyin(phrase, { toneType: 'none', type: 'array', v: true });
  if (!Array.isArray(rawSyllables) || rawSyllables.length !== chars.length) return null;
  const normalized = rawSyllables.map((s) =>
    convert(String(s || ''), { format: 'toneNone' })
      .trim()
      .toLowerCase()
      .replace(/ü/g, 'v')
      .replace(/u:/g, 'v')
  );
  const code = XIAOHE_ADAPTER.pinyinListToCode(normalized);
  if (!code || code.length !== chars.length * 2) return null;
  return code;
}

function cleanRawTitle(raw) {
  return String(raw || '')
    .replace(/<!\[CDATA\[([\s\S]*?)\]\]>/g, '$1')
    .replace(/&amp;/g, '&')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/_/g, ' ')
    .replace(/\s*[（(][^）)]*[）)]\s*$/g, '')
    .replace(/^[#【\[《「『]+|[#】\]》」』]+$/g, '')
    .trim();
}

function isValidZhHotword(term) {
  const chars = Array.from(term);
  if (chars.length < 2 || chars.length > 5) return false;
  if (!chars.every((c) => /^[\u4e00-\u9fff]$/.test(c))) return false;
  if (ZH_NOISE_SUBSTRINGS.some((bad) => term.includes(bad))) return false;
  // Reject repeated single char like 哈哈哈哈
  if (new Set(chars).size === 1) return false;
  return true;
}

function loadCommonEnglishWords() {
  try {
    const subtlex = require('subtlex-word-frequencies');
    const list = Array.isArray(subtlex) ? subtlex : subtlex?.default ?? [];
    const set = new Set();
    // Top 20,000 common lowercase English words should never be hijacked into TitleCase by trending hotwords
    for (let i = 0; i < Math.min(20000, list.length); i++) {
      const w = list[i]?.word;
      if (typeof w === 'string' && w.length >= 2) {
        set.add(w.toLowerCase());
      }
    }
    return set;
  } catch {
    return new Set();
  }
}

function isValidEnHotword(term, commonEnWords) {
  if (term.length < 2 || term.length > 18) return false;
  if (!/^[A-Za-z][A-Za-z0-9.+-]{1,17}$/.test(term)) return false;
  if (term.endsWith('.') || term.endsWith('-') || term.endsWith('+')) return false;
  const lower = term.toLowerCase();
  if (EN_STOPWORDS.has(lower)) return false;
  // Require either non-lowercase proper casing (DeepSeek, iPhone, AI) or digit/symbol
  const hasUpper = /[A-Z]/.test(term);
  const hasDigitOrSymbol = /[0-9.+-]/.test(term);
  const isCamelOrAcronym = /[a-z][A-Z]/.test(term) || /^[A-Z0-9]{2,}$/.test(term) || hasDigitOrSymbol;
  if (!hasUpper && !hasDigitOrSymbol) return false;
  // Never turn everyday English words (`world`, `life`, `library`, `signal`, `films`) into TitleCase hotwords
  if (!isCamelOrAcronym && commonEnWords.has(lower)) return false;
  return true;
}

async function fetchWithTimeout(url, timeoutMs = 12_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      headers: {
        'User-Agent': USER_AGENT,
        Accept: 'application/json, application/xml, text/xml, */*',
      },
      signal: controller.signal,
    });
    if (!res.ok) {
      throw new Error(`HTTP ${res.status}`);
    }
    return await res.text();
  } finally {
    clearTimeout(timer);
  }
}

function formatUtcDateOffset(daysAgo) {
  const d = new Date(Date.now() - daysAgo * 86_400_000);
  const y = d.getUTCFullYear();
  const m = String(d.getUTCMonth() + 1).padStart(2, '0');
  const day = String(d.getUTCDate()).padStart(2, '0');
  return `${y}/${m}/${day}`;
}

async function fetchWikipediaTop(lang) {
  for (const daysAgo of [1, 2]) {
    const datePath = formatUtcDateOffset(daysAgo);
    const url = `https://wikimedia.org/api/rest_v1/metrics/pageviews/top/${lang}.wikipedia/all-access/${datePath}`;
    try {
      const text = await fetchWithTimeout(url);
      const data = JSON.parse(text);
      const articles = data?.items?.[0]?.articles ?? [];
      if (articles.length > 0) {
        return articles
          .filter((a) => {
            const title = String(a?.article || '');
            return title && !WIKI_BLOCKLIST_PREFIXES.some((p) => title.startsWith(p));
          })
          .slice(0, 350)
          .map((a, idx) => ({
            raw: String(a.article),
            weight: Math.max(1.0, 5.5 - (idx / 350) * 4.0),
          }));
      }
    } catch {
      // Try earlier date
    }
  }
  return [];
}

async function fetchGoogleTrendsRss(geo) {
  const url = `https://trends.google.com/trending/rss?geo=${encodeURIComponent(geo)}`;
  try {
    const xml = await fetchWithTimeout(url);
    const items = [];
    const regex = /<item>[\s\S]*?<title>([\s\S]*?)<\/title>[\s\S]*?<\/item>/g;
    let match;
    let idx = 0;
    while ((match = regex.exec(xml)) !== null && idx < 40) {
      items.push({
        raw: match[1],
        weight: Math.max(1.5, 6.0 - (idx / 40) * 3.5),
      });
      idx++;
    }
    return items;
  } catch {
    return [];
  }
}

async function fetchBaiduHotBoard() {
  const url = 'https://top.baidu.com/api/board?platform=wise&tab=realtime';
  try {
    const text = await fetchWithTimeout(url);
    const json = JSON.parse(text);
    const card0 = json?.data?.cards?.[0];
    const outer = Array.isArray(card0?.content) ? card0.content : [];
    const items = [];
    for (const entry of outer) {
      if (Array.isArray(entry?.content)) {
        items.push(...entry.content);
      } else if (entry?.word || entry?.query) {
        items.push(entry);
      }
    }
    return items.slice(0, 50).map((item, idx) => ({
      raw: String(item?.word || item?.query || ''),
      weight: Math.max(1.5, 5.5 - (idx / 50) * 3.0),
    }));
  } catch {
    return [];
  }
}

function extractCandidates(rawText, toSimp, commonEnWords) {
  const cleaned = cleanRawTitle(rawText);
  if (!cleaned) return { zh: [], en: [] };
  const zhOut = [];
  const enOut = [];

  // 1. Direct whole-title match (best for Wikipedia entities & clean Google Trends queries)
  const simpWhole = toSimp(cleaned).replace(/\s+/g, '');
  if (isValidZhHotword(simpWhole)) {
    zhOut.push(simpWhole);
  }
  if (isValidEnHotword(cleaned, commonEnWords)) {
    enOut.push(cleaned);
  }

  // 2. Also split mixed titles like "DeepSeek R1 发布" or "黑神话 悟空" into clean sub-entities
  const tokens = cleaned.split(/[\s,，。！？：:;；|/·—–\-]+/).filter(Boolean);
  for (const tok of tokens) {
    const simpTok = toSimp(tok);
    if (isValidZhHotword(simpTok) && !zhOut.includes(simpTok)) {
      zhOut.push(simpTok);
    }
    // Only extract single-token English words from multi-word titles if they are proper/tech brands
    if (tokens.length <= 3 && isValidEnHotword(tok, commonEnWords) && !enOut.includes(tok)) {
      enOut.push(tok);
    }
  }
  return { zh: zhOut, en: enOut };
}

async function main() {
  const toSimp = buildTradToSimpConverter();
  const commonEnWords = loadCommonEnglishWords();
  const zhScores = new Map(); // phrase -> { code, score }
  const enScores = new Map(); // lower -> { word, score }

  // 1. Load previous hotwords file and apply exponential daily decay
  let prevUpdatedAtMs = 0;
  if (existsSync(OUTPUT_PATH)) {
    try {
      const prev = JSON.parse(readFileSync(OUTPUT_PATH, 'utf8'));
      prevUpdatedAtMs = Date.parse(prev.updatedAt || '') || 0;
      const elapsedDays = prevUpdatedAtMs > 0
        ? Math.max(0, (Date.now() - prevUpdatedAtMs) / 86_400_000)
        : 1;
      const factor = Math.pow(DAILY_DECAY, elapsedDays);
      for (const row of prev.zh ?? []) {
        if (!Array.isArray(row) || row.length < 3) continue;
        const [code, word, score] = row;
        const decayed = Number(score) * factor;
        if (decayed >= MIN_RETAIN_SCORE && typeof code === 'string' && typeof word === 'string') {
          zhScores.set(word, { code, score: decayed });
        }
      }
      for (const row of prev.en ?? []) {
        if (!Array.isArray(row) || row.length < 3) continue;
        const [lower, word, score] = row;
        const decayed = Number(score) * factor;
        if (decayed >= MIN_RETAIN_SCORE && typeof lower === 'string' && typeof word === 'string') {
          enScores.set(lower, { word, score: decayed });
        }
      }
    } catch {
      // Ignore corrupt previous file
    }
  }

  const addZh = (term, weight) => {
    const code = phraseToXiaoheCode(term);
    if (!code) return;
    const prev = zhScores.get(term);
    const nextScore = Math.min(20, (prev?.score ?? 0) + weight);
    zhScores.set(term, { code, score: nextScore });
  };

  const addEn = (word, weight) => {
    const lower = word.toLowerCase();
    const prev = enScores.get(lower);
    // Prefer canonical mixed-case spelling over all-lowercase
    const chosenWord = prev && /[A-Z]/.test(prev.word) && !/[A-Z]/.test(word) ? prev.word : word;
    const nextScore = Math.min(20, (prev?.score ?? 0) + weight);
    enScores.set(lower, { word: chosenWord, score: nextScore });
  };

  // Seed evergreen high-value tech/contemporary terms with gentle floor
  for (const term of SEED_ZH_TERMS) {
    if (!zhScores.has(term) || (zhScores.get(term)?.score ?? 0) < 3.0) {
      addZh(term, 3.0 - (zhScores.get(term)?.score ?? 0));
    }
  }
  for (const term of SEED_EN_TERMS) {
    const lower = term.toLowerCase();
    if (!enScores.has(lower) || (enScores.get(lower)?.score ?? 0) < 3.0) {
      addEn(term, 3.0 - (enScores.get(lower)?.score ?? 0));
    }
  }

  // 2. Fetch all public trending sources in parallel
  const [zhWiki, enWiki, gtTw, gtHk, gtSg, gtUs, baidu] = await Promise.all([
    fetchWikipediaTop('zh'),
    fetchWikipediaTop('en'),
    fetchGoogleTrendsRss('TW'),
    fetchGoogleTrendsRss('HK'),
    fetchGoogleTrendsRss('SG'),
    fetchGoogleTrendsRss('US'),
    fetchBaiduHotBoard(),
  ]);

  const activeSources = [];
  const ingest = (name, items, scale = 1.0) => {
    if (items.length === 0) return;
    activeSources.push(`${name}(${items.length})`);
    for (const item of items) {
      const { zh, en } = extractCandidates(item.raw, toSimp, commonEnWords);
      for (const z of zh) addZh(z, item.weight * scale);
      for (const e of en) addEn(e, item.weight * scale);
    }
  };

  ingest('zh.wikipedia', zhWiki, 1.0);
  ingest('en.wikipedia', enWiki, 0.7);
  ingest('google-trends-TW', gtTw, 0.9);
  ingest('google-trends-HK', gtHk, 0.8);
  ingest('google-trends-SG', gtSg, 0.8);
  ingest('google-trends-US', gtUs, 0.75);
  ingest('baidu-hot', baidu, 1.0);

  const sortedZh = Array.from(zhScores.entries())
    .sort((a, b) => b[1].score - a[1].score || a[0].localeCompare(b[0]))
    .slice(0, MAX_ZH_ENTRIES)
    .map(([word, info]) => [info.code, word, round2(info.score)]);

  const sortedEn = Array.from(enScores.entries())
    .sort((a, b) => b[1].score - a[1].score || a[0].localeCompare(b[0]))
    .slice(0, MAX_EN_ENTRIES)
    .map(([lower, info]) => [lower, info.word, round2(info.score)]);

  const payload = {
    version: 1,
    updatedAt: new Date().toISOString(),
    sources: activeSources,
    zh: sortedZh,
    en: sortedEn,
  };

  mkdirSync(dirname(OUTPUT_PATH), { recursive: true });
  writeFileSync(OUTPUT_PATH, `${JSON.stringify(payload)}\n`, 'utf8');

  const sizeKb = (Buffer.byteLength(JSON.stringify(payload), 'utf8') / 1024).toFixed(1);
  console.log(
    `Updated ${OUTPUT_PATH}: ${sortedZh.length} ZH + ${sortedEn.length} EN hotwords (${sizeKb} KB) from [${activeSources.join(', ')}]`
  );
}

main().catch((err) => {
  console.error('Failed to update hotwords:', err);
  process.exit(1);
});

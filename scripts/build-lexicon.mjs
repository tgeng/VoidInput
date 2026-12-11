import { createRequire } from 'node:module';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { pinyin, polyphonic, convert } from 'pinyin-pro';
import { getShuangpinAdapter } from '../src/core/shuangpin.ts';

const XIAOHE_ADAPTER = getShuangpinAdapter('xiaohe');
const pinyinSyllableToXiaohe = (s) => XIAOHE_ADAPTER.pinyinToCode(s);
const pinyinListToXiaohe = (list) => XIAOHE_ADAPTER.pinyinListToCode(list);
const VALID_XIAOHE_CODES = XIAOHE_ADAPTER.validCodes;

const require = createRequire(import.meta.url);
const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const OUTPUT_PATH = resolve(ROOT_DIR, 'src/data/lexicon.generated.json');

const BOOK_CHAR_TOTAL = 193504018;
const MOVIE_CHAR_TOTAL = 46841097;
const BOOK_WORD_TOTAL = 16560059569;
const MOVIE_WORD_TOTAL = 33546516;

const MAX_CHARS = 9000;
const MAX_PHRASES = 42000;
const MAX_ENGLISH = 62000;

function round2(n) {
  return Math.round(n * 100) / 100;
}

function shareToLogFreq(share) {
  return round2(Math.log(share * 1e8 + 1));
}

function buildSimplifiedCharSet(dictEntries) {
  const simpChars = new Set();
  for (const entry of dictEntries) {
    if (entry.simp) {
      for (const ch of entry.simp) {
        if (/^[\u4e00-\u9fff]$/.test(ch)) {
          simpChars.add(ch);
        }
      }
    }
  }
  return simpChars;
}

function normalizePinyinSyllable(rawPy) {
  let norm = convert(rawPy, { format: 'toneNone' })
    .trim()
    .toLowerCase()
    .replace(/ü/g, 'v')
    .replace(/u:/g, 'v');
  if (norm === 'ng' || norm === 'n' || norm === 'm') {
    return 'en';
  }
  return norm;
}

function buildCharTable(
  simpChars,
  bookCharFreq,
  movieCharFreq,
  pinyinFreq,
  dictEntries = [],
  phrases = {},
  curatedPhrases = []
) {
  // Map single char -> Map<xiaoheCode, empiricalReadingWeight>
  const pfMap = new Map();
  for (const [key, rawCount] of Object.entries(pinyinFreq)) {
    if (key.length < 2) continue;
    const ch = key[0];
    if (!simpChars.has(ch)) continue;
    const rawPy = key.slice(1);
    const norm = normalizePinyinSyllable(rawPy);
    if (norm === 'r') continue; // erhua suffix, not standalone char reading
    const code = pinyinSyllableToXiaohe(norm);
    if (!code) continue;
    const count = Number(rawCount) || 0;
    if (count <= 0) continue;
    let map = pfMap.get(ch);
    if (!map) {
      map = new Map();
      pfMap.set(ch, map);
    }
    map.set(code, (map.get(code) || 0) + count);
  }

  // Combine book + movie char relative frequencies
  const allCharKeys = new Set([
    ...Object.keys(bookCharFreq),
    ...Object.keys(movieCharFreq),
  ]);
  const rankedChars = [];
  for (const ch of allCharKeys) {
    if (!/^[\u4e00-\u9fff]$/.test(ch) || !simpChars.has(ch)) continue;
    const bookCount = Number(bookCharFreq[ch]?.count || 0);
    const movieCount = Number(movieCharFreq[ch]?.count || 0);
    const share = 0.72 * (bookCount / BOOK_CHAR_TOTAL) + 0.28 * (movieCount / MOVIE_CHAR_TOTAL);
    if (share > 0) {
      rankedChars.push([ch, share]);
    }
  }
  rankedChars.sort((a, b) => b[1] - a[1]);
  const topChars = rankedChars.slice(0, MAX_CHARS);

  // Colloquial secondary readings that improve real-world Shuangpin typing
  const COLLOQUIAL_EXTRA_CODES = {
    谁: [['uw', 0.15]], // shei alongside shui (uv)
    嗯: [['en', 1.0]],  // en instead of ng
    啥: [['ua', 1.0]],
  };

  const chars = {};
  const addEntry = (code, ch, logFreq) => {
    if (!chars[code]) chars[code] = [];
    const existing = chars[code].find((item) => item[0] === ch);
    if (existing) {
      if (logFreq > existing[1]) existing[1] = logFreq;
    } else {
      chars[code].push([ch, logFreq]);
    }
  };

  for (const [ch, share] of topChars) {
    const empirical = pfMap.get(ch);
    if (empirical && empirical.size > 0) {
      let totalWeight = 0;
      for (const w of empirical.values()) totalWeight += w;
      const primary = pinyin(ch, { toneType: 'none', type: 'array', v: true })[0];
      const primaryCode = primary ? pinyinSyllableToXiaohe(normalizePinyinSyllable(primary)) : null;
      if (primaryCode && !empirical.has(primaryCode)) {
        // Empirical classical/corpus table omitted the modern primary reading (e.g. 佛 fo, 嗨 hei)
        empirical.set(primaryCode, totalWeight);
        totalWeight *= 2;
      }
      for (const [code, w] of empirical.entries()) {
        const weightedShare = share * (w / totalWeight);
        addEntry(code, ch, shareToLogFreq(weightedShare));
      }
      if (COLLOQUIAL_EXTRA_CODES[ch]) {
        for (const [extraCode, factor] of COLLOQUIAL_EXTRA_CODES[ch]) {
          addEntry(extraCode, ch, shareToLogFreq(share * factor));
        }
      }
    } else {
      const primary = pinyin(ch, { toneType: 'none', type: 'array', v: true })[0];
      const polyList = polyphonic(ch, { toneType: 'none', type: 'array', v: true })[0] || [];
      const primaryCode = primary ? pinyinSyllableToXiaohe(normalizePinyinSyllable(primary)) : null;
      const otherCodes = [];
      for (const py of polyList) {
        const c = pinyinSyllableToXiaohe(normalizePinyinSyllable(py));
        if (c && c !== primaryCode && !otherCodes.includes(c)) {
          otherCodes.push(c);
        }
      }
      if (primaryCode) {
        const primaryFactor = otherCodes.length > 0 ? 0.85 : 1.0;
        addEntry(primaryCode, ch, shareToLogFreq(share * primaryFactor));
        if (otherCodes.length > 0) {
          const perOther = (0.15 * share) / otherCodes.length;
          for (const oc of otherCodes) {
            addEntry(oc, ch, shareToLogFreq(perOther));
          }
        }
      } else if (COLLOQUIAL_EXTRA_CODES[ch]) {
        for (const [extraCode, factor] of COLLOQUIAL_EXTRA_CODES[ch]) {
          addEntry(extraCode, ch, shareToLogFreq(share * factor));
        }
      }
    }
  }

  // Guarantee that EVERY Simplified Chinese character appearing anywhere in `phrases`
  // (plus CURATED_ZH_PHRASES) also exists in `chars` under its Xiaohe reading(s), using
  // a clean low floor (capped at 3.0 and strictly below existing chars when possible) so
  // it never disrupts top-1 frequent chars while remaining selectable in ReselectBar.
  const phraseCharReadings = new Map();
  const recordPhraseReading = (ch, code) => {
    if (!/^[\u4e00-\u9fff]$/.test(ch) || !simpChars.has(ch)) return;
    let set = phraseCharReadings.get(ch);
    if (!set) {
      set = new Set();
      phraseCharReadings.set(ch, set);
    }
    if (code) set.add(code);
  };
  for (const [phraseCode, entries] of Object.entries(phrases)) {
    for (const [word] of entries) {
      if (phraseCode.length === word.length * 2) {
        for (let i = 0; i < word.length; i++) {
          recordPhraseReading(word[i], phraseCode.slice(i * 2, i * 2 + 2));
        }
      } else {
        for (const ch of word) {
          recordPhraseReading(ch, null);
        }
      }
    }
  }
  for (const [phrase] of curatedPhrases) {
    for (const ch of phrase) {
      recordPhraseReading(ch, null);
    }
  }

  const charsMissingAnyEntry = new Set();
  for (const ch of phraseCharReadings.keys()) {
    charsMissingAnyEntry.add(ch);
  }
  const dictReadings = new Map();
  if (charsMissingAnyEntry.size > 0) {
    for (const entry of dictEntries) {
      if (!entry.simp || !charsMissingAnyEntry.has(entry.simp)) continue;
      const rawPy = entry.searchablePinyin || entry.pinyin;
      if (!rawPy) continue;
      const code = pinyinSyllableToXiaohe(normalizePinyinSyllable(rawPy));
      if (!code) continue;
      let codes = dictReadings.get(entry.simp);
      if (!codes) {
        codes = new Set();
        dictReadings.set(entry.simp, codes);
      }
      codes.add(code);
    }
  }

  const includedChars = new Set(topChars.map(([ch]) => ch));
  for (const [ch, phraseCodes] of phraseCharReadings.entries()) {
    const targetCodes = new Set(phraseCodes);
    if (!includedChars.has(ch)) {
      for (const c of dictReadings.get(ch) || []) targetCodes.add(c);
      const emp = pfMap.get(ch);
      if (emp && emp.size > 0) {
        for (const c of emp.keys()) targetCodes.add(c);
      }
      if (targetCodes.size === 0) {
        const primary = pinyin(ch, { toneType: 'none', type: 'array', v: true })[0];
        const primaryCode = primary
          ? pinyinSyllableToXiaohe(normalizePinyinSyllable(primary))
          : null;
        if (primaryCode) targetCodes.add(primaryCode);
      }
    }
    for (const code of targetCodes) {
      const existingList = chars[code];
      if (existingList && existingList.some(([existingCh]) => existingCh === ch)) {
        continue;
      }
      const lowestExistingScore =
        existingList && existingList.length > 0
          ? Math.min(...existingList.map(([, s]) => s))
          : 3.5;
      const fallbackScore = round2(Math.max(0.1, Math.min(lowestExistingScore - 0.5, 2.5)));
      addEntry(code, ch, fallbackScore);
    }
  }

  // Ensure every valid Xiaohe syllable has deterministic descending sort
  for (const code of Object.keys(chars)) {
    chars[code].sort((a, b) => b[1] - a[1]);
  }
  return chars;
}

// Curated modern Chinese tech / IME / daily conversational phrases (2..4 chars)
// ensuring coverage even when absent from 2010 book/subtitle corpora.
const CURATED_ZH_PHRASES = [
  ['输入法', 1.8e-5],
  ['浏览器', 1.8e-5],
  ['程序员', 1.6e-5],
  ['上下文', 1.5e-5],
  ['不知道', 4.0e-5],
  ['没关系', 3.0e-5],
  ['没问题', 2.5e-5],
  ['怎么样', 3.5e-5],
  ['为什么', 5.0e-5],
  ['是不是', 2.5e-5],
  ['对不对', 1.5e-5],
  ['有没有', 2.0e-5],
  ['能不能', 2.0e-5],
  ['好不好', 1.5e-5],
  ['要不要', 1.5e-5],
  ['差不多', 2.5e-5],
  ['看起来', 1.8e-5],
  ['说实话', 1.5e-5],
  ['实际上', 1.5e-5],
  ['大概率', 1.2e-5],
  ['大模型', 1.8e-5],
  ['智能体', 1.2e-5],
  ['提示词', 1.2e-5],
  ['知识库', 1.2e-5],
  ['代码库', 1.2e-5],
  ['工作区', 1.2e-5],
  ['版本号', 1.0e-5],
  ['依赖项', 1.0e-5],
  ['快捷键', 1.5e-5],
  ['输入框', 1.2e-5],
  ['选词框', 1.2e-5],
  ['候选框', 1.2e-5],
  ['小鹤', 1.5e-5],
  ['双拼', 1.5e-5],
  ['混输', 1.5e-5],
  ['忘筌', 1.2e-5],
  ['得鱼忘筌', 2e-6],
  ['开源', 1.8e-5],
  ['后端', 1.8e-5],
  ['前端', 1.8e-5],
  ['插件', 1.8e-5],
  ['扩展', 1.6e-5],
  ['组件', 1.6e-5],
  ['接口', 1.8e-5],
  ['框架', 1.8e-5],
  ['调试', 1.6e-5],
  ['部署', 1.8e-5],
  ['重构', 1.5e-5],
  ['编译', 1.5e-5],
  ['打包', 1.5e-5],
  ['构建', 1.5e-5],
  ['缓存', 1.5e-5],
  ['并发', 1.5e-5],
  ['异步', 1.5e-5],
  ['线程', 1.4e-5],
  ['协程', 1.2e-5],
  ['内存', 1.6e-5],
  ['性能', 1.6e-5],
  ['延迟', 1.6e-5],
  ['报错', 1.5e-5],
  ['日志', 1.4e-5],
  ['文档', 1.5e-5],
  ['注释', 1.3e-5],
  ['分支', 1.4e-5],
  ['提交', 1.4e-5],
  ['合并', 1.4e-5],
  ['推送', 1.3e-5],
  ['拉取', 1.2e-5],
  ['仓库', 1.4e-5],
  ['显卡', 1.3e-5],
  ['算力', 1.3e-5],
  ['向量', 1.2e-5],
  ['语义', 1.4e-5],
  ['微调', 1.2e-5],
  ['推理', 1.4e-5],
  ['光标', 1.2e-5],
  ['你好', 3.0e-5],
  ['谢谢', 5.0e-5],
  ['好了', 2.5e-5],
  ['重写', 1.2e-5],
  ['中文', 1.8e-5],
  ['英文', 1.6e-5],
  ['写代码', 1.5e-5],
  // Modern UI / IME / everyday conversational phrases missing or underrepresented in 2010 corpora
  ['上屏', 2.2e-5],
  ['下划线', 2.6e-5],
  ['自定义', 2.8e-5],
  ['正确率', 2.2e-5],
  ['准确率', 2.2e-5],
  ['命中率', 1.4e-5],
  ['成功率', 1.6e-5],
  ['选字', 2.0e-5],
  ['选词', 2.2e-5],
  ['候选', 2.4e-5],
  ['候选字', 2.0e-5],
  ['候选词', 2.2e-5],
  ['单字', 2.4e-5],
  ['词组', 2.8e-5],
  ['短语', 1.6e-5],
  ['挪到', 2.0e-5],
  ['移到', 2.0e-5],
  ['滑到', 1.6e-5],
  ['弹出', 2.6e-5],
  ['弹窗', 2.0e-5],
  ['预览', 2.4e-5],
  ['箭头', 2.0e-5],
  ['方向键', 1.8e-5],
  ['上下', 3.0e-5],
  ['左右', 2.8e-5],
  ['按你', 2.2e-5],
  ['就像', 3.2e-5],
  ['就想', 2.4e-5],
  ['很高', 3.2e-5],
  ['智能', 3.0e-5],
  ['拼写', 2.0e-5],
  ['拼写检查', 1.8e-5],
  ['置信度', 1.6e-5],
  ['高置信', 1.2e-5],
  ['看不到', 2.2e-5],
  ['看不清', 2.0e-5],
  ['不太', 3.5e-5],
  ['太暗', 1.4e-5],
  ['太少', 1.6e-5],
  ['太多', 2.2e-5],
  ['看不太清', 1.5e-5],
  ['输入框', 2.0e-5],
  ['文本框', 1.5e-5],
  ['多行', 1.8e-5],
  ['单行', 1.8e-5],
  ['换行', 1.8e-5],
  ['强制', 2.2e-5],
  ['界面', 2.6e-5],
  ['页面', 2.6e-5],
  ['网页', 2.2e-5],
  ['复杂', 2.4e-5],
  ['推荐', 2.6e-5],
  ['做法', 2.2e-5],
  ['基础', 2.4e-5],
  ['之上', 2.0e-5],
  ['加上', 2.6e-5],
  ['显示', 2.8e-5],
  ['隐藏', 2.0e-5],
  ['默认', 2.4e-5],
  ['手动', 2.0e-5],
  ['自动', 2.8e-5],
  ['锁定', 2.2e-5],
  ['覆盖', 2.0e-5],
  ['保留', 2.2e-5],
  ['混合', 2.2e-5],
  ['列表', 2.4e-5],
  ['格式', 3.5e-5],
  ['不对', 4.5e-5],
  ['调大', 2.0e-5],
  ['一遍', 3.2e-5],
  ['跑一遍', 2.4e-5],
  ['加到', 2.6e-5],
  ['加载', 3.2e-5],
  ['组件', 3.4e-5],
  ['先用', 2.2e-5],
  ['再切', 1.8e-5],
  ['改完', 2.4e-5],
  ['提一个', 2.0e-5],
  ['请检查', 2.6e-5],
  ['先在', 2.4e-5],
  ['表里', 1.8e-5],
  ['排列', 2.0e-5],
  ['实时', 2.4e-5],
  ['效果', 2.8e-5],
  ['确认', 2.6e-5],
  ['取消', 2.4e-5],
  ['修改', 2.6e-5],
  ['调整', 2.6e-5],
  ['切换', 2.4e-5],
  ['开启', 2.2e-5],
  ['关闭', 2.4e-5],
  ['设置', 2.6e-5],
  ['配置', 2.4e-5],
  ['附近', 2.4e-5],
  ['故意', 2.0e-5],
  ['弄错', 1.8e-5],
  ['打错', 1.8e-5],
  ['选好', 1.8e-5],
  ['挪开', 1.6e-5],
  ['移开', 1.6e-5],
  ['点击', 2.4e-5],
  ['双击', 1.6e-5],
  ['下载', 2.4e-5],
  ['解压', 1.8e-5],
  ['安装', 2.4e-5],
  ['刷新', 2.0e-5],
  ['选项', 2.6e-5],
  ['直出', 2.0e-5],
  ['试一试', 2.6e-5],
  ['看一看', 2.4e-5],
  ['想一想', 2.4e-5],
  ['说一说', 2.2e-5],
  ['问一问', 2.2e-5],
  ['找一找', 2.0e-5],
  ['改一改', 2.0e-5],
  ['测一测', 2.0e-5],
  ['写一写', 2.0e-5],
  ['读一读', 2.0e-5],
  ['查一查', 2.0e-5],
  ['用一用', 2.0e-5],
  ['换一换', 2.0e-5],
  ['选一选', 2.0e-5],
  ['比一比', 2.0e-5],
  ['点一点', 2.0e-5],
  ['这句话', 3.2e-5],
  ['那句话', 2.6e-5],
  ['同音字', 2.4e-5],
  ['多音字', 2.2e-5],
  ['看得懂', 2.6e-5],
  ['看不懂', 2.8e-5],
  ['听得懂', 2.4e-5],
  ['听不懂', 2.6e-5],
  ['做不到', 2.4e-5],
  ['找不到', 2.6e-5],
  ['想不到', 2.2e-5],
  ['没想到', 2.8e-5],
  ['不确定', 2.6e-5],
  ['不需要', 3.0e-5],
  ['不太好', 2.4e-5],
  ['等一下', 2.6e-5],
  ['一会儿', 2.6e-5],
  ['按理说', 2.2e-5],
  ['说不定', 2.4e-5],
  ['听起来', 2.4e-5],
  ['写出来', 2.4e-5],
  ['打出来', 2.4e-5],
  ['选出来', 2.0e-5],
  ['跳回去', 2.0e-5],
  ['往回跳', 1.8e-5],
  ['手动改', 1.8e-5],
  ['为啥', 2.6e-5],
  ['干啥', 2.0e-5],
  ['有啥', 2.0e-5],
  ['没啥', 2.2e-5],
  ['说啥', 1.8e-5],
  ['看啥', 1.6e-5],
  ['做啥', 1.6e-5],
  ['了呢', 2.0e-5],
  ['毫秒', 2.4e-5],
  ['滚轮', 2.0e-5],
  ['槽位', 1.8e-5],
  ['回退', 2.2e-5],
  ['归档', 2.0e-5],
  ['结句', 1.4e-5],
  ['微任务', 1.6e-5],
  ['校验', 2.0e-5],
  ['钉死', 1.4e-5],
  ['截胡', 1.4e-5],
  ['标签页', 2.0e-5],
  ['工具栏', 2.0e-5],
  ['超时', 2.4e-5],
  ['导致', 3.0e-5],
  ['约束', 2.2e-5],
  ['太低', 2.2e-5],
  ['太高', 2.2e-5],
  ['回事', 2.6e-5],
  ['怎么回事', 3.0e-5],
  ['原生', 2.2e-5],
  ['句式', 1.8e-5],
  ['升级', 2.0e-5],
  ['优化', 2.4e-5],
  ['修复', 2.2e-5],
  ['反馈', 2.0e-5],
  ['迭代', 1.6e-5],
  ['流畅', 1.8e-5],
  ['卡顿', 1.6e-5],
  ['离线', 1.8e-5],
  ['本地', 2.4e-5],
  ['云端', 1.8e-5],
  ['端侧', 1.4e-5],
  ['同步', 2.0e-5],
  ['体验', 2.4e-5],
  ['顺手', 1.6e-5],
  ['搞定', 1.8e-5],
  ['试一下', 2.0e-5],
  ['看一下', 2.4e-5],
  ['改一下', 2.0e-5],
  ['测一下', 1.6e-5],
  ['深色', 1.6e-5],
  ['浅色', 1.6e-5],
  ['高亮', 1.8e-5],
  ['背景', 2.2e-5],
  ['前景', 1.6e-5],
  ['字体', 2.0e-5],
  ['字号', 1.6e-5],
  ['字符', 2.2e-5],
  ['按钮', 2.2e-5],
  ['菜单', 2.0e-5],
  ['键盘', 2.2e-5],
  ['鼠标', 2.2e-5],
  ['滚动', 1.8e-5],
  ['翻页', 1.6e-5],
  ['截图', 1.8e-5],
  ['粘贴', 1.8e-5],
  ['复制', 2.2e-5],
  ['撤销', 1.8e-5],
  ['重做', 1.4e-5],
  ['搜索', 2.4e-5],
  ['过滤', 1.8e-5],
  ['排序', 1.8e-5],
  ['分页', 1.5e-5],
  ['聚焦', 1.6e-5],
  ['失焦', 1.3e-5],
  ['聊天', 2.0e-5],
  ['评论', 2.2e-5],
  ['文档', 2.2e-5],
  ['笔记', 2.0e-5],
  ['邮件', 2.0e-5],
];

// Translated foreign names heavily overrepresented in movie subtitles that hijack everyday Chinese syllables
const MOVIE_NAME_DAMPEN = new Set([
  '安妮',
  '艾米',
  '杰克',
  '玛丽',
  '比利',
  '露西',
  '汤姆',
  '查理',
  '萨姆',
  '凯特',
  '珍妮',
  '丽莎',
  '苏珊',
  '托尼',
  '丹尼',
  '米奇',
]);

function buildPhraseTable(simpChars, bookWordFreq, movieWordFreq) {
  const allWords = new Set([
    ...Object.keys(bookWordFreq),
    ...Object.keys(movieWordFreq),
  ]);

  const wordShareMap = new Map();
  for (const word of allWords) {
    if (word.length < 2 || word.length > 4) continue;
    if (!/^[\u4e00-\u9fff]{2,4}$/.test(word)) continue;
    let isSimp = true;
    for (const ch of word) {
      if (!simpChars.has(ch)) {
        isSimp = false;
        break;
      }
    }
    if (!isSimp) continue;

    const bookCount = Number(bookWordFreq[word]?.count || 0);
    const movieCount = Number(movieWordFreq[word]?.count || 0);
    let share = 0.72 * (bookCount / BOOK_WORD_TOTAL) + 0.28 * (movieCount / MOVIE_WORD_TOTAL);
    if (MOVIE_NAME_DAMPEN.has(word)) {
      share *= 0.08;
    }
    if (share > 0) {
      wordShareMap.set(word, share);
    }
  }

  for (const [word, minShare] of CURATED_ZH_PHRASES) {
    const existing = wordShareMap.get(word) || 0;
    if (minShare > existing) {
      wordShareMap.set(word, minShare);
    }
  }

  const ranked = [...wordShareMap.entries()].sort((a, b) => b[1] - a[1]);
  const topPhrases = ranked.slice(0, MAX_PHRASES);

  // Also ensure curated phrases are always present even if ranked past cutoff
  const topSet = new Set(topPhrases.map(([w]) => w));
  for (const [word] of CURATED_ZH_PHRASES) {
    if (!topSet.has(word) && wordShareMap.has(word)) {
      topPhrases.push([word, wordShareMap.get(word)]);
    }
  }

  const phrases = {};
  for (const [word, share] of topPhrases) {
    const syllables = pinyin(word, { toneType: 'none', type: 'array', v: true });
    if (!syllables || syllables.length !== word.length) continue;
    const normalized = syllables.map(normalizePinyinSyllable);
    const code = pinyinListToXiaohe(normalized);
    if (!code) continue;

    const score = shareToLogFreq(share);
    if (!phrases[code]) phrases[code] = [];
    const existing = phrases[code].find((item) => item[0] === word);
    if (existing) {
      if (score > existing[1]) existing[1] = score;
    } else {
      phrases[code].push([word, score]);
    }
  }

  // Explicit Xiaohe code overrides for polyphone phrases where pinyin-pro picks an alternate reading
  // (e.g. 重构 = chong gou -> isgz, not zhong gou -> vsgz) and core modern tech/daily phrases.
  const POLYPHONE_PHRASE_OVERRIDES = [
    ['isgz', '重构', 9.2],
    ['isxp', '重写', 8.6],
    ['iszo', '重做', 8.2],
    ['vedr', '这段', 9.0],
    ['budv', '不对', 9.4],
    ['pmyi', '偏移', 8.0],
    ['glbn', '光标', 8.8],
  ];
  for (const [code, word, minScore] of POLYPHONE_PHRASE_OVERRIDES) {
    if (!phrases[code]) phrases[code] = [];
    const existing = phrases[code].find((item) => item[0] === word);
    if (existing) {
      if (minScore > existing[1]) existing[1] = minScore;
    } else {
      phrases[code].push([word, minScore]);
    }
  }

  for (const code of Object.keys(phrases)) {
    phrases[code].sort((a, b) => b[1] - a[1]);
    if (phrases[code].length > 16) {
      phrases[code] = phrases[code].slice(0, 16);
    }
  }

  return phrases;
}

// Curated ~150+ tech/programming words with canonical casing.
// Note: 2-letter acronyms that collide with common Xiaohe codes (e.g. ts/js/ci/cd/pr)
// are omitted here unless explicitly in BILINGUAL_HOMOGRAPHS (UI/AI) or illegal in Xiaohe (OS/IP/DB/ML/OK).
const CURATED_TECH_WORDS = [
  ['react', 'React', 10.6],
  ['reactjs', 'React.js', 9.6],
  ['typescript', 'TypeScript', 10.6],
  ['javascript', 'JavaScript', 10.6],
  ['prosemirror', 'ProseMirror', 10.2],
  ['chrome', 'Chrome', 10.8],
  ['chromium', 'Chromium', 9.8],
  ['github', 'GitHub', 10.8],
  ['gitlab', 'GitLab', 9.8],
  ['bitbucket', 'Bitbucket', 9.4],
  ['webgpu', 'WebGPU', 10.2],
  ['webgl', 'WebGL', 9.8],
  ['webassembly', 'WebAssembly', 9.8],
  ['wasm', 'Wasm', 9.8],
  ['webrtc', 'WebRTC', 9.8],
  ['websocket', 'WebSocket', 9.8],
  ['llm', 'LLM', 10.6],
  ['llms', 'LLMs', 10.0],
  ['slm', 'SLM', 9.8],
  ['api', 'API', 11.2],
  ['apis', 'APIs', 10.2],
  ['pwa', 'PWA', 10.0],
  ['ollama', 'Ollama', 10.2],
  ['jev', 'jev', 9.8],
  ['dom', 'DOM', 10.4],
  ['shadowdom', 'ShadowDOM', 9.6],
  ['docker', 'Docker', 10.6],
  ['kubernetes', 'Kubernetes', 10.0],
  ['python', 'Python', 10.6],
  ['rust', 'Rust', 10.4],
  ['linux', 'Linux', 10.6],
  ['ubuntu', 'Ubuntu', 10.0],
  ['debian', 'Debian', 9.6],
  ['macos', 'macOS', 10.2],
  ['ios', 'iOS', 10.2],
  ['android', 'Android', 10.2],
  ['windows', 'Windows', 10.4],
  ['tailwind', 'Tailwind', 10.2],
  ['tailwindcss', 'TailwindCSS', 9.8],
  ['vscode', 'VSCode', 10.4],
  ['nextjs', 'Next.js', 10.4],
  ['nodejs', 'Node.js', 10.4],
  ['vuejs', 'Vue.js', 9.8],
  ['nuxtjs', 'Nuxt.js', 9.6],
  ['vue', 'Vue', 10.2],
  ['angular', 'Angular', 10.0],
  ['svelte', 'Svelte', 10.0],
  ['vite', 'Vite', 10.2],
  ['vitest', 'Vitest', 10.2],
  ['webpack', 'Webpack', 10.0],
  ['esbuild', 'esbuild', 10.0],
  ['rollup', 'Rollup', 9.6],
  ['playwright', 'Playwright', 9.8],
  ['jest', 'Jest', 9.8],
  ['eslint', 'ESLint', 9.8],
  ['prettier', 'Prettier', 9.8],
  ['biome', 'Biome', 9.6],
  ['tsconfig', 'tsconfig', 9.6],
  ['npm', 'npm', 10.4],
  ['pnpm', 'pnpm', 10.2],
  ['yarn', 'yarn', 10.0],
  ['bun', 'Bun', 9.8],
  ['deno', 'Deno', 9.8],
  ['cargo', 'Cargo', 9.8],
  ['git', 'git', 10.6],
  ['html', 'HTML', 10.6],
  ['css', 'CSS', 10.6],
  ['scss', 'SCSS', 9.6],
  ['svg', 'SVG', 10.2],
  ['json', 'JSON', 10.8],
  ['yaml', 'YAML', 10.0],
  ['toml', 'TOML', 9.6],
  ['xml', 'XML', 10.0],
  ['csv', 'CSV', 10.0],
  ['sql', 'SQL', 10.6],
  ['sqlite', 'SQLite', 10.0],
  ['postgresql', 'PostgreSQL', 10.0],
  ['postgres', 'Postgres', 10.0],
  ['mysql', 'MySQL', 10.0],
  ['mongodb', 'MongoDB', 10.0],
  ['redis', 'Redis', 10.2],
  ['prisma', 'Prisma', 9.8],
  ['drizzle', 'Drizzle', 9.6],
  ['graphql', 'GraphQL', 10.2],
  ['grpc', 'gRPC', 9.8],
  ['rest', 'REST', 10.0],
  ['http', 'HTTP', 10.6],
  ['https', 'HTTPS', 10.6],
  ['url', 'URL', 10.8],
  ['urls', 'URLs', 10.0],
  ['uri', 'URI', 9.8],
  ['dns', 'DNS', 10.2],
  ['ssh', 'SSH', 10.4],
  ['ssl', 'SSL', 10.0],
  ['tls', 'TLS', 10.0],
  ['tcp', 'TCP', 10.0],
  ['udp', 'UDP', 9.8],
  ['cdn', 'CDN', 10.0],
  ['cors', 'CORS', 10.0],
  ['oauth', 'OAuth', 10.0],
  ['jwt', 'JWT', 10.2],
  ['sdk', 'SDK', 10.4],
  ['cli', 'CLI', 10.4],
  ['ide', 'IDE', 10.4],
  ['gui', 'GUI', 9.8],
  ['ssr', 'SSR', 9.8],
  ['spa', 'SPA', 9.8],
  ['mvp', 'MVP', 10.0],
  ['cpu', 'CPU', 10.4],
  ['gpu', 'GPU', 10.6],
  ['npu', 'NPU', 9.8],
  ['vram', 'VRAM', 9.8],
  ['cuda', 'CUDA', 10.0],
  ['ssd', 'SSD', 10.0],
  ['ram', 'RAM', 10.2],
  ['aws', 'AWS', 10.4],
  ['gcp', 'GCP', 10.0],
  ['azure', 'Azure', 10.0],
  ['vercel', 'Vercel', 10.0],
  ['cloudflare', 'Cloudflare', 10.0],
  ['supabase', 'Supabase', 9.8],
  ['firebase', 'Firebase', 9.8],
  ['nginx', 'Nginx', 10.0],
  ['terraform', 'Terraform', 9.8],
  ['openai', 'OpenAI', 10.6],
  ['anthropic', 'Anthropic', 10.2],
  ['claude', 'Claude', 10.4],
  ['gemini', 'Gemini', 10.4],
  ['gpt', 'GPT', 10.6],
  ['deepmind', 'DeepMind', 10.0],
  ['huggingface', 'HuggingFace', 9.8],
  ['pytorch', 'PyTorch', 10.2],
  ['tensorflow', 'TensorFlow', 10.0],
  ['rag', 'RAG', 10.0],
  ['lora', 'LoRA', 9.8],
  ['nlp', 'NLP', 10.0],
  ['golang', 'Golang', 10.0],
  ['kotlin', 'Kotlin', 10.0],
  ['swift', 'Swift', 10.0],
  ['ruby', 'Ruby', 10.0],
  ['php', 'PHP', 10.0],
  ['scala', 'Scala', 9.6],
  ['zig', 'Zig', 9.6],
  ['bash', 'Bash', 10.0],
  ['zsh', 'Zsh', 9.8],
  ['vim', 'Vim', 10.0],
  ['neovim', 'Neovim', 10.0],
  ['figma', 'Figma', 10.2],
  ['notion', 'Notion', 10.2],
  ['slack', 'Slack', 10.2],
  ['discord', 'Discord', 10.2],
  ['linear', 'Linear', 10.0],
  ['obsidian', 'Obsidian', 9.8],
  ['markdown', 'Markdown', 10.2],
  ['codemirror', 'CodeMirror', 9.8],
  ['tiptap', 'Tiptap', 9.6],
  ['monaco', 'Monaco', 9.8],
  ['contenteditable', 'contentEditable', 9.8],
  ['indexeddb', 'IndexedDB', 9.8],
  ['localstorage', 'localStorage', 9.8],
  ['serviceworker', 'ServiceWorker', 9.6],
  ['devtools', 'DevTools', 10.0],
  ['localhost', 'localhost', 10.4],
  ['latency', 'latency', 10.2],
  ['throughput', 'throughput', 9.8],
  ['benchmark', 'benchmark', 10.0],
  ['async', 'async', 10.4],
  ['await', 'await', 10.4],
  ['regex', 'regex', 10.2],
  ['middleware', 'middleware', 10.0],
  ['webhook', 'webhook', 10.0],
  ['payload', 'payload', 10.0],
  ['schema', 'schema', 10.2],
  ['tokenizer', 'tokenizer', 9.8],
  ['embedding', 'embedding', 10.0],
  ['embeddings', 'embeddings', 9.8],
  ['refactor', 'refactor', 10.0],
  ['debugger', 'debugger', 9.8],
  ['profiler', 'profiler', 9.6],
  ['viewport', 'viewport', 9.8],
  ['frontend', 'frontend', 10.2],
  ['backend', 'backend', 10.2],
  ['fullstack', 'fullstack', 9.8],
  ['serverless', 'serverless', 9.8],
  ['microservice', 'microservice', 9.6],
  ['microservices', 'microservices', 9.6],
  ['viterbi', 'Viterbi', 9.6],
  ['symspell', 'SymSpell', 9.6],
  ['shuangpin', 'Shuangpin', 9.6],
  ['xiaohe', 'Xiaohe', 9.6],
  ['pinyin', 'Pinyin', 9.8],
  ['voidinput', 'VoidInput', 10.0],
  ['node', 'node', 10.4],
  ['code', 'code', 10.6],
  ['data', 'data', 10.6],
  ['mode', 'mode', 10.2],
  ['page', 'page', 10.2],
  ['path', 'path', 10.2],
  ['role', 'role', 10.0],
  ['rule', 'rule', 10.0],
  // Everyday computing, dev, CLI & chat terms often missing from movie subtitle corpora
  ['folder', 'folder', 10.2],
  ['folders', 'folders', 9.6],
  ['config', 'config', 10.4],
  ['configs', 'configs', 9.6],
  ['default', 'default', 10.6],
  ['defaults', 'defaults', 9.6],
  ['keyboard', 'keyboard', 10.6],
  ['keyboards', 'keyboards', 9.6],
  ['decoder', 'decoder', 10.0],
  ['encoder', 'encoder', 9.8],
  ['diff', 'diff', 10.4],
  ['diffs', 'diffs', 9.6],
  ['dir', 'dir', 10.0],
  ['dirs', 'dirs', 9.4],
  ['src', 'src', 10.4],
  ['req', 'req', 10.0],
  ['res', 'res', 10.0],
  ['btn', 'btn', 10.0],
  ['cfg', 'cfg', 10.0],
  ['ctx', 'ctx', 10.0],
  ['arg', 'arg', 9.8],
  ['args', 'args', 9.8],
  ['env', 'env', 10.2],
  ['dev', 'dev', 10.4],
  ['prod', 'prod', 10.0],
  ['repo', 'repo', 10.4],
  ['repos', 'repos', 9.6],
  ['lint', 'lint', 10.0],
  ['auth', 'auth', 10.2],
  ['init', 'init', 10.2],
  ['sync', 'sync', 10.2],
  ['util', 'util', 9.8],
  ['utils', 'utils', 10.0],
  ['impl', 'impl', 7.5],
  ['spec', 'spec', 10.0],
  ['docs', 'docs', 10.4],
  ['pkg', 'pkg', 9.8],
  ['deps', 'deps', 9.8],
  ['commit', 'commit', 10.4],
  ['commits', 'commits', 9.8],
  ['rebase', 'rebase', 9.8],
  ['stash', 'stash', 9.6],
  ['deploy', 'deploy', 10.2],
  ['plugin', 'plugin', 10.2],
  ['plugins', 'plugins', 9.8],
  ['widget', 'widget', 9.8],
  ['modal', 'modal', 9.8],
  ['popup', 'popup', 10.0],
  ['navbar', 'navbar', 9.6],
  ['sidebar', 'sidebar', 9.8],
  ['tooltip', 'tooltip', 9.8],
  ['dropdown', 'dropdown', 9.8],
  ['caret', 'caret', 9.8],
  ['cursor', 'cursor', 10.2],
  ['scroll', 'scroll', 10.2],
  ['hover', 'hover', 10.0],
  ['blur', 'blur', 9.8],
  ['retry', 'retry', 10.0],
  ['cache', 'cache', 11.8],
  ['push', 'push', 12.4],
  ['pull', 'pull', 11.8],
  ['null', 'null', 12.4],
  ['undefined', 'undefined', 11.8],
  ['sync', 'sync', 12.2],
  ['timeout', 'timeout', 12.0],
  ['roadmap', 'roadmap', 11.6],
  ['deploy', 'deploy', 11.8],
  ['profile', 'profile', 11.8],
  ['comment', 'comment', 11.8],
  ['issue', 'issue', 11.8],
  ['review', 'review', 11.8],
  ['local', 'local', 11.8],
  ['next', 'next', 11.8],
  ['slack', 'Slack', 11.8],
  ['ollama', 'Ollama', 11.8],
  ['gemini', 'Gemini', 11.8],
  ['nano', 'Nano', 11.2],
  ['queue', 'queue', 10.0],
  ['lexer', 'lexer', 9.6],
  ['parser', 'parser', 10.0],
  ['ast', 'ast', 9.6],
  ['module', 'module', 10.4],
  ['modules', 'modules', 10.0],
  ['pipeline', 'pipeline', 10.2],
  ['bug', 'bug', 10.8],
  ['bugs', 'bugs', 10.2],
  ['thx', 'thx', 9.8],
  ['pls', 'pls', 9.8],
  ['lmk', 'lmk', 9.8],
  ['asap', 'asap', 9.8],
  ['idk', 'idk', 9.8],
  ['btw', 'btw', 9.8],
  ['imo', 'imo', 9.6],
  ['fyi', 'fyi', 9.8],
  ['tldr', 'tldr', 9.6],
  ['wip', 'wip', 9.6],
  ['lgtm', 'lgtm', 9.8],
  ['baz', 'baz', 9.2],
  ['qux', 'qux', 9.2],
  ['foo', 'foo', 10.4],
  ['bar', 'bar', 10.2],
  ['const', 'const', 11.4],
  ['var', 'var', 10.6],
  ['fn', 'fn', 10.2],
  ['func', 'func', 10.2],
  ['obj', 'obj', 10.4],
  ['arr', 'arr', 10.4],
  ['str', 'str', 10.4],
  ['num', 'num', 10.2],
  ['idx', 'idx', 10.2],
  ['len', 'len', 10.2],
  ['val', 'val', 10.2],
  ['err', 'err', 10.4],
  ['msg', 'msg', 10.2],
  ['div', 'div', 10.2],
  ['span', 'span', 10.2],
  ['href', 'href', 10.2],
  ['props', 'props', 10.4],
  ['params', 'params', 10.4],
  ['kwargs', 'kwargs', 9.8],
  ['typeof', 'typeof', 10.4],
  ['keyof', 'keyof', 10.0],
  ['readonly', 'readonly', 10.2],
  ['instanceof', 'instanceof', 10.0],
  ['namespace', 'namespace', 10.0],
  ['struct', 'struct', 10.2],
  ['enum', 'enum', 10.2],
  ['trait', 'trait', 10.0],
  ['pub', 'pub', 10.0],
  ['mut', 'mut', 10.0],
  ['nullptr', 'nullptr', 9.8],
  ['sizeof', 'sizeof', 10.0],
  ['typedef', 'typedef', 9.8],
  ['int', 'int', 10.6],
  ['float', 'float', 10.4],
  ['bool', 'bool', 10.4],
  ['uint', 'uint', 9.8],
  ['usize', 'usize', 9.8],
  ['isize', 'isize', 9.6],
  ['println', 'println', 10.0],
  ['printf', 'printf', 10.0],
  ['malloc', 'malloc', 9.8],
  ['vec', 'vec', 10.0],
  ['fmt', 'fmt', 10.0],
  ['argv', 'argv', 9.8],
  ['argc', 'argc', 9.8],
  ['cwd', 'cwd', 9.8],
  ['pid', 'pid', 9.8],
  ['eof', 'eof', 9.8],
  ['nan', 'NaN', 9.8],
  // 2-letter acronyms (illegal in Xiaohe, bilingual homographs, or common dev abbreviations)
  ['ui', 'UI', 9.0],
  ['ai', 'AI', 9.0],
  ['os', 'OS', 10.0],
  ['ip', 'IP', 10.0],
  ['db', 'DB', 10.0],
  ['ml', 'ML', 10.0],
  ['pr', 'pr', 10.0],
  ['ci', 'ci', 8.2],
  ['cd', 'cd', 8.2],
  ['vm', 'VM', 9.8],
  ['qa', 'QA', 9.8],
  ['ok', 'ok', 10.8],
  // Generic systems, compiler, runtime, and ML terms underrepresented in movie subtitles
  ['deallocate', 'deallocate', 9.4],
  ['deallocation', 'deallocation', 9.6],
  ['deallocations', 'deallocations', 9.2],
  ['deallocator', 'deallocator', 9.2],
  ['realloc', 'realloc', 9.6],
  ['reallocate', 'reallocate', 9.4],
  ['reallocation', 'reallocation', 9.4],
  ['calloc', 'calloc', 9.4],
  ['deserialize', 'deserialize', 9.4],
  ['deserialization', 'deserialization', 9.4],
  ['deserializer', 'deserializer', 9.2],
  ['serialize', 'serialize', 9.4],
  ['serialization', 'serialization', 9.4],
  ['serializer', 'serializer', 9.2],
  ['uninitialized', 'uninitialized', 9.4],
  ['initialized', 'initialized', 9.4],
  ['initializer', 'initializer', 9.2],
  ['initializers', 'initializers', 9.0],
  ['serializers', 'serializers', 9.0],
  ['deserializers', 'deserializers', 9.0],
  ['microbenchmark', 'microbenchmark', 9.2],
  ['microbenchmarks', 'microbenchmarks', 9.0],
  ['overprovision', 'overprovision', 9.2],
  ['subcommand', 'subcommand', 9.2],
  ['subcommands', 'subcommands', 9.0],
  ['nonblocking', 'nonblocking', 9.4],
  ['deadlock', 'deadlock', 9.6],
  ['deadlocked', 'deadlocked', 9.2],
  ['livelock', 'livelock', 9.2],
  ['worktree', 'worktree', 9.4],
  ['worktrees', 'worktrees', 9.2],
  ['monorepo', 'monorepo', 9.4],
  ['reproducer', 'reproducer', 9.4],
  ['reproducers', 'reproducers', 9.0],
  ['toolchain', 'toolchain', 9.4],
  ['toolchains', 'toolchains', 9.0],
  ['subagent', 'subagent', 9.4],
  ['subagents', 'subagents', 9.2],
  ['sidecar', 'sidecar', 9.4],
  ['sidecars', 'sidecars', 9.2],
  ['backpressure', 'backpressure', 9.2],
  ['idempotent', 'idempotent', 9.4],
  ['coalescing', 'coalescing', 9.2],
  ['sharding', 'sharding', 9.4],
  ['replicated', 'replicated', 9.2],
  ['unsharded', 'unsharded', 9.2],
  ['prefetch', 'prefetch', 9.4],
  ['prefetched', 'prefetched', 9.0],
  ['prefill', 'prefill', 9.4],
  ['logprob', 'logprob', 9.4],
  ['logprobs', 'logprobs', 9.2],
  ['tokenization', 'tokenization', 9.4],
  ['tokenize', 'tokenize', 9.4],
  ['quantize', 'quantize', 9.4],
  ['quantized', 'quantized', 9.4],
  ['quantization', 'quantization', 9.4],
  ['dequantize', 'dequantize', 9.2],
  ['dequantized', 'dequantized', 9.0],
  ['dequantization', 'dequantization', 9.0],
  ['multihost', 'multihost', 9.2],
  ['multicore', 'multicore', 9.4],
  ['multithreaded', 'multithreaded', 9.2],
  ['allocator', 'allocator', 9.4],
  ['allocators', 'allocators', 9.2],
  ['allocations', 'allocations', 9.2],
  ['mutator', 'mutator', 9.2],
  ['finalizer', 'finalizer', 9.2],
  ['safepoint', 'safepoint', 9.2],
  ['safepoints', 'safepoints', 9.0],
  ['coroutine', 'coroutine', 9.4],
  ['coroutines', 'coroutines', 9.2],
  ['bytecode', 'bytecode', 9.4],
  ['codegen', 'codegen', 9.4],
  ['miscompile', 'miscompile', 9.2],
  ['miscompilation', 'miscompilation', 9.2],
  ['inlining', 'inlining', 9.2],
  ['inlined', 'inlined', 9.0],
  ['devirtualize', 'devirtualize', 9.2],
  ['devirtualization', 'devirtualization', 9.2],
  ['virtualize', 'virtualize', 9.2],
  ['virtualization', 'virtualization', 9.2],
  ['vectorize', 'vectorize', 9.2],
  ['vectorization', 'vectorization', 9.2],
  ['parallelize', 'parallelize', 9.2],
  ['parallelization', 'parallelization', 9.2],
  ['desync', 'desync', 9.2],
  ['resync', 'resync', 9.2],
  ['rebalance', 'rebalance', 9.2],
  ['rebalanced', 'rebalanced', 9.0],
  ['rehash', 'rehash', 9.2],
  ['rehashed', 'rehashed', 9.0],
  ['eviction', 'eviction', 9.2],
  ['refcount', 'refcount', 9.2],
  ['bitmask', 'bitmask', 9.4],
  ['bitfield', 'bitfield', 9.2],
  ['ringbuffer', 'ringbuffer', 9.2],
  ['lockfree', 'lockfree', 9.2],
  ['lockless', 'lockless', 9.0],
  ['waitfree', 'waitfree', 9.2],
  ['spinlock', 'spinlock', 9.4],
  ['rwlock', 'rwlock', 9.2],
  ['futex', 'futex', 9.2],
  ['syscall', 'syscall', 9.4],
  ['syscalls', 'syscalls', 9.2],
  ['cgroup', 'cgroup', 9.2],
  ['cgroups', 'cgroups', 9.2],
  ['overlayfs', 'overlayfs', 9.2],
  ['tmpfs', 'tmpfs', 9.2],
  ['kprobe', 'kprobe', 9.2],
  ['ebpf', 'eBPF', 9.4],
  ['flamegraph', 'flamegraph', 9.4],
  ['flamegraphs', 'flamegraphs', 9.0],
  ['backtrace', 'backtrace', 9.4],
  ['backtraces', 'backtraces', 9.0],
  ['stacktrace', 'stacktrace', 9.4],
  ['p99', 'P99', 9.6],
];

// Proper nouns from SUBTLEX that legitimately retain capitalization
const PROPER_CASE_OVERRIDES = new Map([
  ['monday', 'Monday'],
  ['tuesday', 'Tuesday'],
  ['wednesday', 'Wednesday'],
  ['thursday', 'Thursday'],
  ['friday', 'Friday'],
  ['saturday', 'Saturday'],
  ['sunday', 'Sunday'],
  ['january', 'January'],
  ['february', 'February'],
  ['march', 'March'],
  ['april', 'April'],
  ['june', 'June'],
  ['july', 'July'],
  ['august', 'August'],
  ['september', 'September'],
  ['october', 'October'],
  ['november', 'November'],
  ['december', 'December'],
  ['english', 'English'],
  ['chinese', 'Chinese'],
  ['japanese', 'Japanese'],
  ['korean', 'Korean'],
  ['french', 'French'],
  ['german', 'German'],
  ['spanish', 'Spanish'],
  ['america', 'America'],
  ['american', 'American'],
  ['china', 'China'],
  ['japan', 'Japan'],
  ['europe', 'Europe'],
  ['london', 'London'],
  ['paris', 'Paris'],
  ['google', 'Google'],
  ['apple', 'Apple'],
  ['microsoft', 'Microsoft'],
  ['amazon', 'Amazon'],
  ['youtube', 'YouTube'],
  ['twitter', 'Twitter'],
  ['facebook', 'Facebook'],
  ['wikipedia', 'Wikipedia'],
  ['christmas', 'Christmas'],
  ['usa', 'USA'],
  ['nasa', 'NASA'],
  ['fbi', 'FBI'],
  ['cia', 'CIA'],
  ['nyc', 'NYC'],
  ['tv', 'TV'],
  ['pdf', 'PDF'],
  ['usb', 'USB'],
  ['dvd', 'DVD'],
  ['phd', 'PhD'],
  ['ceo', 'CEO'],
  ['cto', 'CTO'],
  ['cfo', 'CFO'],
]);

const CONTRACTION_FRAGMENTS = new Set([
  'll',
  're',
  've',
  'don',
  'didn',
  'doesn',
  'isn',
  'aren',
  'wasn',
  'weren',
  'hasn',
  'haven',
  'hadn',
  'wouldn',
  'couldn',
  'shouldn',
  'mustn',
  'needn',
  'shan',
  'ain',
]);

// Genuine 2-letter English words allowed from SUBTLEX (excludes foreign subtitle particles like
// "de", "le", "la", "ba", "ge", "ni", "wo", "ta", "bu", "yi" and fillers like "uh" = 上 / "ah" = 昂).
const ALLOWED_TWO_LETTER_ENGLISH = new Set([
  'ad',
  'am',
  'an',
  'as',
  'at',
  'ax',
  'be',
  'by',
  'dj',
  'do',
  'dr',
  'eu',
  'ex',
  'go',
  'ha',
  'he',
  'hi',
  'hr',
  'id',
  'if',
  'in',
  'io',
  'is',
  'it',
  'js',
  'me',
  'mr',
  'ms',
  'my',
  'no',
  'of',
  'oh',
  'ok',
  'on',
  'or',
  'ox',
  'pc',
  'pm',
  'py',
  'so',
  'st',
  'to',
  'ts',
  'tv',
  'uk',
  'um',
  'up',
  'us',
  'vs',
  'we',
]);

// Known misspellings that appear in movie subtitles and must never become exact matches
const SUBTLEX_TYPO_BLOCKLIST = new Set([
  'untill',
  'wierd',
  'definately',
  'seperate',
  'occured',
  'recieve',
  'becuase',
  'freind',
  'comming',
  'goverment',
  'enviroment',
  'langauge',
  'teh',
  'wiht',
  'shoud',
  'diffrent',
  'accomodate',
  'necesary',
  'experiance',
  'availble',
]);

// Curated modern software, AI/ML, product, workplace & academic English vocabulary
// that post-dates or is underrepresented in 2009 SUBTLEX movie subtitles.
const CURATED_MODERN_ENGLISH = [
  // Software engineering, systems, web & architecture
  'schemas', 'endpoint', 'endpoints', 'webhooks', 'payloads', 'monorepo', 'monorepos',
  'polyfill', 'polyfills', 'hydration', 'debounce', 'debounced', 'debouncing', 'throttling',
  'pagination', 'paginated', 'refactoring', 'refactored', 'refactors', 'deprecated',
  'deprecation', 'instantiate', 'instantiated', 'instantiation', 'serialization',
  'deserialization', 'serialize', 'deserialize', 'polymorphism', 'encapsulation',
  'concurrency', 'concurrent', 'asynchronous', 'synchronous', 'deterministic',
  'nondeterministic', 'idempotent', 'idempotency', 'heuristic', 'heuristics',
  'telemetry', 'observability', 'scalability', 'maintainability', 'interoperability',
  'granularity', 'ephemeral', 'resilient', 'resilience', 'orchestrator', 'orchestration',
  'containerize', 'containerized', 'dockerfile', 'helm', 'ansible', 'prometheus',
  'grafana', 'kafka', 'elasticsearch', 'snowflake', 'databricks', 'langchain',
  'openjev', 'quantization', 'quantized', 'finetune', 'finetuned', 'finetuning',
  'inference', 'logits', 'softmax', 'backpropagation', 'transformers', 'hallucination',
  'hallucinations', 'tokenization', 'tokenizers', 'autocomplete', 'autocompleted', 'autocorrect',
  'autosave', 'autosaved', 'autofill', 'backfill', 'backoff', 'hotfix', 'hotfixes', 'rollout',
  'rollback', 'failover', 'sharding', 'benchmarking', 'benchmarks', 'bottlenecks',
  'workaround', 'workarounds', 'boilerplate', 'codebase', 'codebases', 'changelog',
  'changelogs', 'lockfile', 'monolith', 'composable', 'declarative', 'imperative',
  'immutable', 'immutability', 'stateless', 'stateful', 'typecheck', 'typechecking',
  'linter', 'linters', 'formatter', 'bundler', 'transpiler', 'runtime', 'runtimes',
  'sandboxed', 'sandboxing', 'cryptographic', 'checksum', 'checksums', 'plaintext',
  'ciphertext', 'passkey', 'passkeys', 'cronjob', 'daemons', 'stdout', 'stderr', 'stdin',
  'symlink', 'symlinks', 'dotfiles', 'readme', 'roadmaps', 'backlog', 'standup',
  'standups', 'retrospective', 'retrospectives', 'onboarding', 'offboarding',
  'stakeholder', 'stakeholders', 'deliverable', 'deliverables', 'actionable',
  'syncing', 'synced', 'unblock', 'unblocked', 'prioritize', 'prioritized',
  'prioritization', 'deprioritize', 'workflow', 'workflows', 'playbook', 'playbooks',
  'runbook', 'runbooks', 'postmortem', 'postmortems', 'mitigate', 'mitigated',
  'mitigation', 'triage', 'triaged', 'triaging', 'takeaway', 'takeaways', 'tradeoff',
  'tradeoffs', 'blocker', 'blockers', 'upskill', 'prototyping', 'wireframe',
  'wireframes', 'mockup', 'mockups', 'usability', 'accessibility', 'localization',
  'internationalization', 'breakpoints', 'flexbox', 'keyframes', 'popover', 'popovers',
  'snackbar', 'breadcrumbs', 'checkbox', 'checkboxes', 'textarea', 'combobox', 'listbox',
  'menubar', 'toolbar', 'statusbar', 'scrollbar', 'scrollbars', 'keystroke', 'keystrokes',
  'hotkey', 'hotkeys', 'shortcuts', 'clipboard', 'typeahead', 'substring', 'substrings',
  'wildcard', 'wildcards', 'delimiter', 'delimiters', 'whitespace', 'newline', 'newlines',
  'unicode', 'ascii', 'emoji', 'emojis', 'frontmatter', 'permalink', 'permalinks',
  'metadata', 'canonical', 'paradigms', 'ubiquitous', 'pragmatic', 'disambiguate',
  'disambiguation', 'verbosity', 'ergonomic', 'ergonomics', 'frictionless', 'seamlessly',
  'granular', 'holistic', 'ecosystem', 'ecosystems', 'cadence', 'misalignment', 'realign',
  'incentivize', 'incentivized', 'baselines', 'ablation', 'holdout', 'dataset', 'datasets',
  'corpora', 'lexicon', 'lexicons', 'bigram', 'bigrams', 'trigram', 'trigrams', 'unigram',
  'unigrams', 'stochastic', 'bayesian', 'calibrated', 'calibration', 'overfit',
  'overfitting', 'underfit', 'generalization', 'percentile', 'percentiles', 'histogram',
  'histograms', 'dashboards', 'alerting', 'uptime', 'downtime', 'startups', 'cofounder',
  'cofounders', 'freelancer', 'coworker', 'coworkers', 'teammate', 'teammates',
  'mentorship', 'podcast', 'podcasts', 'newsletter', 'newsletters', 'webinar', 'webinars',
  'livestream', 'screenshot', 'screenshots', 'screencast', 'algorithmic', 'curation',
  'bookmarks', 'bookmarking', 'unsubscribe', 'unsubscribed', 'cherrypick', 'rebasing',
  'worktree', 'worktrees', 'reflog', 'upstream', 'downstream', 'prerelease', 'prereleased', 'semver',
  'tarball', 'kubectl', 'sidecar', 'namespaces', 'replicas', 'autoscaling', 'autoscale', 'autoscaled',
  'deadlocks', 'mutex', 'semaphore', 'coroutine', 'coroutines', 'goroutine', 'goroutines',
  'destructuring', 'memoize', 'memoized', 'memoization', 'currying', 'functor',
  'generics', 'tuple', 'tuples', 'enum', 'enums', 'struct', 'structs', 'mixin', 'mixins',
  'metaprogramming', 'bytecode', 'rasterization', 'framebuffer', 'bitrate', 'framerate',
  'hidpi', 'websockets', 'worklet', 'sessionstorage', 'turnstile', 'netlify',
  'planetscale', 'upstash', 'posthog', 'datadog', 'pagerduty', 'airtable', 'webflow',
  'substack', 'arxiv', 'pypi', 'duckdb', 'clickhouse', 'memcached', 'dynamodb',
  'firestore', 'qdrant', 'pgvector', 'meilisearch', 'algolia', 'mistral', 'deepseek',
  'qwen', 'llama', 'gemma', 'chatgpt', 'copilot', 'vllm', 'numpy', 'scipy', 'pandas',
  'polars', 'matplotlib', 'jupyter', 'wandb', 'mlflow', 'parquet', 'jsonl', 'ndjson',
  'restful', 'jsonrpc', 'base64', 'brotli', 'zstd',
  // High-value formal / workplace / academic English
  'accommodate', 'accommodation', 'bureaucracy', 'bureaucratic', 'entrepreneur',
  'unanimous', 'terminology', 'traceable', 'conflate', 'conflated', 'caveats',
  'decouple', 'decoupled', 'decoupling', 'delineate', 'delineated', 'discrepancy',
  'discrepancies', 'empirical', 'empirically', 'erroneous', 'erroneously', 'exacerbate',
  'exacerbated', 'extensible', 'extensibility', 'extrapolate', 'extrapolation',
  'feasibility', 'fluctuate', 'fluctuation', 'fluctuations', 'heterogeneous',
  'homogeneous', 'idiosyncratic', 'inadvertent', 'inadvertently', 'inconsistent',
  'inconsistency', 'inconsistencies', 'incremental', 'incrementally', 'indispensable',
  'inevitable', 'inevitably', 'infrastructure', 'inherent', 'inherently', 'initialize',
  'initialized', 'initializing', 'initialization', 'intermittent', 'intermittently',
  'interpolate', 'interpolation', 'intrinsic', 'intrinsically', 'invalidate',
  'invalidated', 'invalidation', 'invariant', 'invariants', 'isomorphic', 'irrelevant',
  'irrespective', 'lifecycle', 'lifecycles', 'malformed', 'nonblocking', 'orthogonal',
  'orthogonality', 'parameterize', 'parameterized', 'performant', 'persisted',
  'persistence', 'pluggable', 'predominant', 'predominantly', 'prerequisite',
  'prerequisites', 'proactive', 'proactively', 'propagate', 'propagated', 'propagating',
  'propagation', 'provenance', 'reconcile', 'reconciliation', 'recursively', 'redundancy',
  'redundant', 'regression', 'regressions', 'remediate', 'remediation', 'reproducible',
  'reproducibility', 'retroactive', 'retroactively', 'robustness', 'scaffolding',
  'semantics', 'semantic', 'semantically', 'speculative', 'speculatively', 'streamline',
  'streamlined', 'streamlining', 'subsequent', 'subsequently', 'substantiate', 'succinct',
  'succinctly', 'supersede', 'superseded', 'syntactic', 'syntactically', 'taxonomy',
  'transient', 'transitively', 'traversal', 'traverse', 'traversed', 'traversing',
  'trivial', 'trivially', 'unambiguous', 'unambiguously', 'unbounded', 'unhandled',
  'unidirectional', 'bidirectional', 'unintended', 'unpredictable', 'unresponsive',
  'unstructured', 'untrusted', 'validate', 'validated', 'validating', 'validation',
  'validator', 'validators', 'variadic', 'vectorized', 'verifiable', 'versatile',
  'versatility', 'viability', 'volatility', 'vulnerability', 'vulnerabilities',
];

function buildEnglishTable(subtlexEntries, phrases) {
  let subtlexTotal = 0;
  for (const entry of subtlexEntries) {
    subtlexTotal += entry.count || 0;
  }

  const english = {};
  let added = 0;
  for (const entry of subtlexEntries) {
    if (added >= MAX_ENGLISH) break;
    if ((entry.count || 0) < 2) continue;
    const raw = entry.word;
    if (!raw || raw.length < 2) continue;
    if (!/^[a-zA-Z]+$/.test(raw)) continue;
    const lower = raw.toLowerCase();
    if (CONTRACTION_FRAGMENTS.has(lower)) continue;
    if (SUBTLEX_TYPO_BLOCKLIST.has(lower)) continue;
    if (lower.length === 2 && !ALLOWED_TWO_LETTER_ENGLISH.has(lower)) continue;
    // Guard against obscure low-frequency 4-letter subtitle words colliding with common 2-char Chinese Xiaohe phrases
    // (e.g. "bung"=不能, "vill"=质量, "ziti"=字体, "haha"=哈哈, "yule"=娱乐)
    if (lower.length === 4 && entry.count < 25 && phrases[lower]?.[0]?.[1] >= 7.0) {
      continue;
    }

    const canonical = PROPER_CASE_OVERRIDES.get(lower) ?? lower;
    const logFreq = shareToLogFreq(entry.count / subtlexTotal);
    english[lower] = [canonical, logFreq];
    added++;
  }

  for (const word of CURATED_MODERN_ENGLISH) {
    const lower = word.toLowerCase();
    const existing = english[lower];
    const minScore = 8.4;
    if (!existing) {
      english[lower] = [lower, minScore];
    } else if (existing[1] < minScore) {
      english[lower] = [existing[0], minScore];
    }
  }

  for (const [lower, canonical, minScore] of CURATED_TECH_WORDS) {
    const existing = english[lower];
    const score = existing ? round2(Math.max(existing[1], minScore)) : minScore;
    english[lower] = [canonical, score];
  }

  return english;
}

function main() {
  const start = performance.now();

  const dictEntries = require('chinese-lexicon/dictionary');
  const bookCharFreq = require('chinese-lexicon/statistics/bookCharFrequency.js');
  const movieCharFreq = require('chinese-lexicon/statistics/movieCharFrequency.js');
  const { bookWordFrequencies } = require('chinese-lexicon/statistics/bookWordFrequency.js');
  const { movieWordFrequencies } = require('chinese-lexicon/statistics/movieWordFrequency.js');
  const pinyinFreq = require('chinese-lexicon/statistics/pinyinFrequency.js');
  const subtlexEntries = require('subtlex-word-frequencies/index.json');

  const simpChars = buildSimplifiedCharSet(dictEntries);
  const phrases = buildPhraseTable(simpChars, bookWordFrequencies, movieWordFrequencies);
  const chars = buildCharTable(
    simpChars,
    bookCharFreq,
    movieCharFreq,
    pinyinFreq,
    dictEntries,
    phrases,
    CURATED_ZH_PHRASES
  );
  const english = buildEnglishTable(subtlexEntries, phrases);

  const lexicon = { chars, phrases, english };
  const json = JSON.stringify(lexicon);

  mkdirSync(dirname(OUTPUT_PATH), { recursive: true });
  writeFileSync(OUTPUT_PATH, json, 'utf8');

  const elapsedMs = Math.round(performance.now() - start);
  const charEntries = Object.values(chars).reduce((sum, list) => sum + list.length, 0);
  const phraseEntries = Object.values(phrases).reduce((sum, list) => sum + list.length, 0);
  const enEntries = Object.keys(english).length;
  const sizeKB = (Buffer.byteLength(json, 'utf8') / 1024).toFixed(1);

  console.log(
    `[build-lexicon] Built ${OUTPUT_PATH} (${sizeKB} KB) in ${elapsedMs}ms: ` +
      `${Object.keys(chars).length} char keys (${charEntries} entries, ${VALID_XIAOHE_CODES.size} valid Xiaohe syllables), ` +
      `${Object.keys(phrases).length} phrase keys (${phraseEntries} entries), ` +
      `${enEntries} English entries.`
  );
}

main();

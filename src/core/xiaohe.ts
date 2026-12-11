/**
 * Official Xiaohe Shuangpin (小鹤双拼) keymap, validator, and Pinyin <-> Xiaohe converter.
 * Pure zero-dependency module shared across build scripts, Layer 0 hotword extractor,
 * and Layer 1 joint decoder.
 */

export const XIAOHE_INITIAL_TO_PINYIN: Record<string, string> = {
  b: 'b', p: 'p', m: 'm', f: 'f',
  d: 'd', t: 't', n: 'n', l: 'l',
  g: 'g', k: 'k', h: 'h',
  j: 'j', q: 'q', x: 'x',
  r: 'r', z: 'z', c: 'c', s: 's',
  v: 'zh', i: 'ch', u: 'sh',
  y: 'y', w: 'w',
};

export const XIAOHE_FINAL_TO_PINYIN: Record<string, string[]> = {
  a: ['a'],
  o: ['o', 'uo'],
  e: ['e'],
  i: ['i'],
  u: ['u'],
  v: ['v', 'ui'],
  b: ['in'],
  c: ['ao'],
  d: ['ai'],
  f: ['en'],
  g: ['eng'],
  h: ['ang'],
  j: ['an'],
  k: ['ing', 'uai'],
  l: ['iang', 'uang'],
  m: ['ian'],
  n: ['iao'],
  p: ['ie'],
  q: ['iu'],
  r: ['uan'],
  s: ['ong', 'iong'],
  t: ['ue', 've'],
  w: ['ei'],
  x: ['ia', 'ua'],
  y: ['un'],
  z: ['ou'],
};

export const XIAOHE_ZERO_INITIAL_TO_PINYIN: Record<string, string> = {
  aa: 'a',
  ai: 'ai',
  an: 'an',
  aj: 'an',
  ah: 'ang',
  ao: 'ao',
  ee: 'e',
  ei: 'ei',
  en: 'en',
  eg: 'eng',
  er: 'er',
  oo: 'o',
  ou: 'ou',
};

/** Optional zero-initial keystroke aliases mapped to their canonical 2-key Xiaohe code. */
export const XIAOHE_ZERO_INITIAL_ALIASES: Record<string, string> = {
  aj: 'an',
};

const PINYIN_ZERO_TO_XIAOHE: Record<string, string> = {
  a: 'aa',
  ai: 'ai',
  an: 'an',
  ang: 'ah',
  ao: 'ao',
  e: 'ee',
  ei: 'ei',
  en: 'en',
  eng: 'eg',
  er: 'er',
  o: 'oo',
  ou: 'ou',
};

const PINYIN_FINAL_TO_XIAOHE: Record<string, string> = {
  a: 'a',
  o: 'o',
  uo: 'o',
  e: 'e',
  i: 'i',
  u: 'u',
  v: 'v',
  ü: 'v',
  ai: 'd',
  ei: 'w',
  ui: 'v',
  ao: 'c',
  ou: 'z',
  iu: 'q',
  ie: 'p',
  ue: 't',
  ve: 't',
  üe: 't',
  an: 'j',
  en: 'f',
  in: 'b',
  un: 'y',
  vn: 'y',
  ün: 'y',
  ang: 'h',
  eng: 'g',
  ing: 'k',
  ong: 's',
  iong: 's',
  ia: 'x',
  ua: 'x',
  ian: 'm',
  iang: 'l',
  uang: 'l',
  iao: 'n',
  uai: 'k',
  uan: 'r',
  van: 'r',
  üan: 'r',
};

const STANDARD_PINYIN_SYLLABLES = new Set(
  `a o e ai ei ao ou an en ang eng er
ba bo bai bei bao ban ben bang beng bi bie biao bian bin bing bu
pa po pai pei pao pou pan pen pang peng pi pie piao pian pin ping pu
ma mo me mai mei mao mou man men mang meng mi mie miao miu mian min ming mu
fa fo fei fou fan fen fang feng fu
da de dai dei dao dou dan den dang deng di dia die diao diu dian ding dong du duan dui dun duo
ta te tai tei tao tou tan tang teng ti tie tiao tian ting tong tu tuan tui tun tuo
na ne nai nei nao nou nan nen nang neng ni nie niao niu nian nin niang ning nong nu nuan nun nuo nv nve
la le lai lei lao lou lan lang leng li lia lie liao liu lian lin liang ling long lu luan lun luo lv lve
ga ge gai gei gao gou gan gen gang geng gong gu gua guai guan guang gui gun guo
ka ke kai kei kao kou kan ken kang keng kong ku kua kuai kuan kuang kui kun kuo
ha he hai hei hao hou han hen hang heng hong hu hua huai huan huang hui hun huo
ji jia jie jiao jiu jian jin jiang jing jiong ju juan jue jun
qi qia qie qiao qiu qian qin qiang qing qiong qu quan que qun
xi xia xie xiao xiu xian xin xiang xing xiong xu xuan xue xun
zha zhe zhi zhai zhei zhao zhou zhan zhen zhang zheng zhong zhu zhua zhuai zhuan zhuang zhui zhun zhuo
cha che chi chai chao chou chan chen chang cheng chong chu chua chuai chuan chuang chui chun chuo
sha she shi shai shei shao shou shan shen shang sheng shu shua shuai shuan shuang shui shun shuo
re ri rao rou ran ren rang reng rong ru rua ruan rui run ruo
za ze zi zai zei zao zou zan zen zang zeng zong zu zuan zui zun zuo
ca ce ci cai cao cou can cen cang ceng cong cu cuan cui cun cuo
sa se si sai sao sou san sen sang seng song su suan sui sun suo
ya yi yo ye yao you yan yin yang ying yong yu yuan yue yun
wa wo wai wei wan wen wang weng wu`.split(/\s+/)
);

/** Precomputed map from valid 2-key Xiaohe code -> possible toneless Pinyin syllables */
export const XIAOHE_TO_PINYIN_MAP: Record<string, string[]> = (() => {
  const map: Record<string, string[]> = {};
  for (const [k, py] of Object.entries(XIAOHE_ZERO_INITIAL_TO_PINYIN)) {
    map[k] = [py];
  }
  for (const [k1, ini] of Object.entries(XIAOHE_INITIAL_TO_PINYIN)) {
    for (const [k2, fins] of Object.entries(XIAOHE_FINAL_TO_PINYIN)) {
      for (const f of fins) {
        const candidates = [ini + f];
        if ((ini === 'j' || ini === 'q' || ini === 'x' || ini === 'y') && f.startsWith('v')) {
          candidates.push(ini + 'u' + f.slice(1));
        }
        for (const py of candidates) {
          if (STANDARD_PINYIN_SYLLABLES.has(py)) {
            const code = k1 + k2;
            if (!map[code]) map[code] = [];
            if (!map[code].includes(py)) map[code].push(py);
          }
        }
      }
    }
  }
  return map;
})();

export const VALID_XIAOHE_CODES = new Set(Object.keys(XIAOHE_TO_PINYIN_MAP));

/** Check whether a 2-letter lowercase string is a valid Xiaohe Shuangpin syllable. */
export function isValidXiaoheCode(code: string): boolean {
  return code.length === 2 && VALID_XIAOHE_CODES.has(code);
}

/** Canonicalize a 2-letter lowercase Xiaohe syllable alias (e.g. "aj" -> "an"). */
export function canonicalizeXiaoheCode(code: string): string {
  return XIAOHE_ZERO_INITIAL_ALIASES[code] ?? code;
}

/**
 * Canonicalize 2-key aligned zero-initial aliases inside a lowercase Xiaohe sequence
 * (e.g. "ajqr" -> "anqr", "fhaj" -> "fhan"), leaving any trailing odd key untouched.
 */
export function canonicalizeXiaoheSequence(seq: string): string {
  if (!seq.includes('aj')) return seq;
  let out = '';
  let i = 0;
  for (; i + 2 <= seq.length; i += 2) {
    const pair = seq.slice(i, i + 2);
    out += XIAOHE_ZERO_INITIAL_ALIASES[pair] ?? pair;
  }
  if (i < seq.length) {
    out += seq.slice(i);
  }
  return out;
}

/**
 * Convert a single toneless Pinyin syllable (e.g. "shuang", "lv", "ang", "ju")
 * into its 2-letter Xiaohe Shuangpin key code (e.g. "ul", "lv", "ah", "ju").
 * Returns null if the syllable is invalid.
 */
export function pinyinSyllableToXiaohe(rawSyllable: string): string | null {
  const py = rawSyllable
    .trim()
    .toLowerCase()
    .replace(/ü/g, 'v')
    .replace(/u:/g, 'v')
    .replace(/[1-5]/g, '');

  if (!py) return null;
  if (PINYIN_ZERO_TO_XIAOHE[py]) {
    return PINYIN_ZERO_TO_XIAOHE[py];
  }

  let iniKey: string;
  let rest: string;
  if (py.startsWith('zh')) {
    iniKey = 'v';
    rest = py.slice(2);
  } else if (py.startsWith('ch')) {
    iniKey = 'i';
    rest = py.slice(2);
  } else if (py.startsWith('sh')) {
    iniKey = 'u';
    rest = py.slice(2);
  } else {
    iniKey = py[0];
    rest = py.slice(1);
    if (!XIAOHE_INITIAL_TO_PINYIN[iniKey]) return null;
  }

  // Normalize j/q/x/y + v -> u (since in Xiaohe ju/qu/xu/yu use key 'u')
  if ((iniKey === 'j' || iniKey === 'q' || iniKey === 'x' || iniKey === 'y') && rest === 'v') {
    rest = 'u';
  }

  const finKey = PINYIN_FINAL_TO_XIAOHE[rest];
  if (!finKey) return null;

  const code = iniKey + finKey;
  return VALID_XIAOHE_CODES.has(code) ? code : null;
}

/** Convert an array of Pinyin syllables into a concatenated Xiaohe string. */
export function pinyinListToXiaohe(syllables: string[]): string | null {
  let out = '';
  for (const s of syllables) {
    const code = pinyinSyllableToXiaohe(s);
    if (!code) return null;
    out += code;
  }
  return out;
}

/**
 * Returns true if an entire lowercase ASCII string can be cleanly partitioned
 * into valid 2-key Xiaohe Shuangpin syllables (must have even length).
 */
export function isCompleteXiaoheSequence(seq: string): boolean {
  if (seq.length === 0 || seq.length % 2 !== 0) return false;
  for (let i = 0; i < seq.length; i += 2) {
    if (!VALID_XIAOHE_CODES.has(seq.slice(i, i + 2))) return false;
  }
  return true;
}

/**
 * Fast deterministic English-only check: returns true if the string contains
 * at least one 2-key aligned block that is phonologically ILLEGAL in Xiaohe
 * (e.g. "in", "it", "st", "be", "on", "at", "ex", "ap").
 */
export function hasIllegalXiaohePair(seq: string): boolean {
  for (let i = 0; i + 2 <= seq.length; i += 2) {
    if (!VALID_XIAOHE_CODES.has(seq.slice(i, i + 2))) return true;
  }
  return false;
}

const SINGLE_KEY_EXPANSION_CACHE = new Map<string, string[]>();

/**
 * Expand a single surviving Xiaohe key `ch` into all canonical 2-key Xiaohe
 * syllable codes where either the initial (`[ch, *]`) or final (`[*, ch]`)
 * was dropped, deduplicated in canonical form (e.g. `aj` -> `an`).
 */
export function expandSingleXiaoheKey(ch: string): string[] {
  const lower = ch.toLowerCase();
  if (!/^[a-z]$/.test(lower)) return [];
  const cached = SINGLE_KEY_EXPANSION_CACHE.get(lower);
  if (cached) return cached;

  const seen = new Set<string>();
  const out: string[] = [];
  for (const code of VALID_XIAOHE_CODES) {
    if (code[0] === lower || code[1] === lower) {
      const canon = canonicalizeXiaoheCode(code);
      if (!seen.has(canon)) {
        seen.add(canon);
        out.push(canon);
      }
    }
  }
  SINGLE_KEY_EXPANSION_CACHE.set(lower, out);
  return out;
}

/**
 * Find all syllable indices `k in [0 .. (seq.length + 1) / 2 - 1]` where
 * deleting one key inside syllable `k` explains odd-length sequence `seq`:
 * - prefix `seq.slice(0, 2 * k)` is empty or a complete Xiaohe sequence
 * - suffix `seq.slice(2 * k + 1)` is empty or a complete Xiaohe sequence
 * - surviving single key `seq[2 * k]` expands to >= 1 valid Xiaohe code.
 */
export function findValidOneDropPositions(seq: string): number[] {
  if (seq.length < 3 || seq.length % 2 !== 1 || !/^[a-z]+$/.test(seq)) {
    return [];
  }
  const L = (seq.length + 1) >> 1;
  const positions: number[] = [];
  for (let k = 0; k < L; k++) {
    const pre = seq.slice(0, 2 * k);
    if (pre.length > 0 && !isCompleteXiaoheSequence(pre)) continue;
    const suf = seq.slice(2 * k + 1);
    if (suf.length > 0 && !isCompleteXiaoheSequence(suf)) continue;
    if (expandSingleXiaoheKey(seq[2 * k]).length === 0) continue;
    positions.push(k);
  }
  return positions;
}

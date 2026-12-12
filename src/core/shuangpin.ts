/**
 * Multi-scheme Chinese Shuangpin engine & canonical Xiaohe adapter layer.
 *
 * All 7 mainstream schemes translate cleanly at O(1) cost to/from canonical
 * Xiaohe 2-char syllable keys so the compiled Chinese lexicon and UserLexicon
 * remain single-copy with zero storage bloat and full cross-scheme portability.
 */

export type ShuangpinSchemeId =
  | 'xiaohe'
  | 'zrm'
  | 'microsoft'
  | 'sogou'
  | 'abc'
  | 'ziguang'
  | 'jiajia';

export type InputSchemeId = ShuangpinSchemeId | 'quanpin';

export const SHUANGPIN_SCHEME_IDS: readonly ShuangpinSchemeId[] = [
  'xiaohe',
  'zrm',
  'microsoft',
  'sogou',
  'abc',
  'ziguang',
  'jiajia',
];

export const INPUT_SCHEME_IDS: readonly InputSchemeId[] = [
  ...SHUANGPIN_SCHEME_IDS,
  'quanpin',
];

export function isShuangpinSchemeId(value: unknown): value is ShuangpinSchemeId {
  return typeof value === 'string' && (SHUANGPIN_SCHEME_IDS as readonly string[]).includes(value);
}

export function isInputSchemeId(value: unknown): value is InputSchemeId {
  return typeof value === 'string' && (INPUT_SCHEME_IDS as readonly string[]).includes(value);
}

export function isQuanpinScheme(scheme: unknown): scheme is 'quanpin' {
  return scheme === 'quanpin';
}

/** Standard Mandarin toneless Pinyin syllable inventory (j/q/x/y + ü represented as u). */
export const STANDARD_PINYIN_SYLLABLES = new Set(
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

export interface ShuangpinSchemeSpec {
  id: ShuangpinSchemeId;
  name: string;
  shortName: string;
  description: string;
  usesSemicolon: boolean;
  /** Non-zero initial key -> Mandarin initial ('zh' | 'ch' | 'sh' | consonant) */
  initialMap: Record<string, string>;
  /** Final key -> list of Mandarin finals mapped to that key */
  finalMap: Record<string, string[]>;
  /** Primary zero-initial 2-char key code -> Mandarin zero-initial syllable */
  zeroInitialMap: Record<string, string>;
  /** Alias zero-initial 2-char key code -> primary zero-initial 2-char key code in this scheme */
  zeroInitialAliases: Record<string, string>;
  /** Optional non-zero syllable alias 2-char code -> primary 2-char code in this scheme */
  syllableAliases: Record<string, string>;
  /** Key cap legend shown on the interactive Touch Keyboard */
  keyHints: Record<string, string>;
}

const IDENTITY_SINGLE_INITIALS: Record<string, string> = {
  b: 'b', p: 'p', m: 'm', f: 'f',
  d: 'd', t: 't', n: 'n', l: 'l',
  g: 'g', k: 'k', h: 'h',
  j: 'j', q: 'q', x: 'x',
  r: 'r', z: 'z', c: 'c', s: 's',
  y: 'y', w: 'w',
};

const XIAOHE_SPEC: ShuangpinSchemeSpec = {
  id: 'xiaohe',
  name: '小鹤双拼',
  shortName: '小鹤',
  description: 'zh=v, ch=i, sh=u · 零声母全双字母/韵母首尾',
  usesSemicolon: false,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, v: 'zh', i: 'ch', u: 'sh' },
  finalMap: {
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
  },
  zeroInitialMap: {
    aa: 'a',
    ai: 'ai',
    an: 'an',
    ah: 'ang',
    ao: 'ao',
    ee: 'e',
    ei: 'ei',
    en: 'en',
    eg: 'eng',
    er: 'er',
    oo: 'o',
    ou: 'ou',
  },
  zeroInitialAliases: {
    aj: 'an',
  },
  syllableAliases: {
    jv: 'ju',
    qv: 'qu',
    xv: 'xu',
    yv: 'yu',
  },
  keyHints: {
    q: 'iu',
    w: 'ei',
    e: 'e',
    r: 'uan',
    t: 'ue',
    y: 'un',
    u: 'sh',
    i: 'ch',
    o: 'uo',
    p: 'ie',
    a: 'a',
    s: 'ong',
    d: 'ai',
    f: 'en',
    g: 'eng',
    h: 'ang',
    j: 'an',
    k: 'ing',
    l: 'iang',
    z: 'ou',
    x: 'ia/ua',
    c: 'ao',
    v: 'zh/ui',
    b: 'in',
    n: 'iao',
    m: 'ian',
  },
};

const ZRM_SPEC: ShuangpinSchemeSpec = {
  id: 'zrm',
  name: '自然码',
  shortName: '自然码',
  description: 'zh=v, ch=i, sh=u · ai=l, ing=y, uan=r',
  usesSemicolon: false,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, v: 'zh', i: 'ch', u: 'sh' },
  finalMap: {
    a: ['a'],
    o: ['o', 'uo'],
    e: ['e'],
    i: ['i'],
    u: ['u'],
    v: ['v', 'ui'],
    b: ['ou'],
    c: ['iao'],
    d: ['iang', 'uang'],
    f: ['en'],
    g: ['eng'],
    h: ['ang'],
    j: ['an'],
    k: ['ao'],
    l: ['ai'],
    m: ['ian'],
    n: ['in'],
    p: ['un'],
    q: ['iu'],
    r: ['uan'],
    s: ['ong', 'iong'],
    t: ['ue', 've'],
    w: ['ia', 'ua'],
    x: ['ie'],
    y: ['ing', 'uai'],
    z: ['ei'],
  },
  zeroInitialMap: {
    aa: 'a',
    ai: 'ai',
    an: 'an',
    ah: 'ang',
    ao: 'ao',
    ee: 'e',
    ei: 'ei',
    en: 'en',
    eg: 'eng',
    er: 'er',
    oo: 'o',
    ou: 'ou',
  },
  zeroInitialAliases: {
    aj: 'an',
    al: 'ai',
    ak: 'ao',
    ae: 'ee',
    az: 'ei',
    af: 'en',
    ag: 'eg',
    ab: 'ou',
    ea: 'aa',
    el: 'ai',
    ej: 'an',
    eh: 'ah',
    ek: 'ao',
    eo: 'oo',
    ez: 'ei',
    ef: 'en',
    eb: 'ou',
    oa: 'aa',
    ol: 'ai',
    oj: 'an',
    oh: 'ah',
    ok: 'ao',
    oe: 'ee',
    oz: 'ei',
    of: 'en',
    og: 'eg',
    ob: 'ou',
  },
  syllableAliases: {
    jv: 'ju',
    qv: 'qu',
    xv: 'xu',
    yv: 'yu',
  },
  keyHints: {
    q: 'iu',
    w: 'ia/ua',
    e: 'e',
    r: 'uan',
    t: 'ue',
    y: 'ing',
    u: 'sh',
    i: 'ch',
    o: 'uo',
    p: 'un',
    a: 'a',
    s: 'ong',
    d: 'iang',
    f: 'en',
    g: 'eng',
    h: 'ang',
    j: 'an',
    k: 'ao',
    l: 'ai',
    z: 'ei',
    x: 'ie',
    c: 'iao',
    v: 'zh/ui',
    b: 'ou',
    n: 'in',
    m: 'ian',
  },
};

const MS_SOGOU_COMMON = {
  usesSemicolon: true,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, v: 'zh', i: 'ch', u: 'sh' },
  finalMap: {
    a: ['a'],
    o: ['o', 'uo'],
    e: ['e'],
    i: ['i'],
    u: ['u'],
    v: ['ui'],
    y: ['uai', 'v'],
    b: ['ou'],
    c: ['iao'],
    d: ['iang', 'uang'],
    f: ['en'],
    g: ['eng'],
    h: ['ang'],
    j: ['an'],
    k: ['ao'],
    l: ['ai'],
    m: ['ian'],
    n: ['in'],
    p: ['un'],
    q: ['iu'],
    r: ['uan'],
    s: ['ong', 'iong'],
    t: ['ue', 've'],
    w: ['ia', 'ua'],
    x: ['ie'],
    z: ['ei'],
    ';': ['ing'],
  },
  zeroInitialMap: {
    oa: 'a',
    ol: 'ai',
    oj: 'an',
    oh: 'ang',
    ok: 'ao',
    oe: 'e',
    oz: 'ei',
    of: 'en',
    og: 'eng',
    or: 'er',
    oo: 'o',
    ob: 'ou',
  },
  zeroInitialAliases: {},
  syllableAliases: {
    jv: 'jt',
    qv: 'qt',
    xv: 'xt',
    yv: 'yt',
    lv: 'lt',
    nv: 'nt',
  },
  keyHints: {
    q: 'iu',
    w: 'ia/ua',
    e: 'e',
    r: 'uan',
    t: 'ue',
    y: 'uai/ü',
    u: 'sh',
    i: 'ch',
    o: 'uo/零',
    p: 'un',
    a: 'a',
    s: 'ong',
    d: 'iang',
    f: 'en',
    g: 'eng',
    h: 'ang',
    j: 'an',
    k: 'ao',
    l: 'ai',
    ';': 'ing',
    z: 'ei',
    x: 'ie',
    c: 'iao',
    v: 'zh/ui',
    b: 'ou',
    n: 'in',
    m: 'ian',
  },
};

const MICROSOFT_SPEC: ShuangpinSchemeSpec = {
  id: 'microsoft',
  name: '微软双拼',
  shortName: '微软',
  description: 'zh=v, ch=i, sh=u, ing=;, lv=ly · 零声母 o 引导',
  ...MS_SOGOU_COMMON,
};

const SOGOU_SPEC: ShuangpinSchemeSpec = {
  id: 'sogou',
  name: '搜狗双拼',
  shortName: '搜狗',
  description: 'zh=v, ch=i, sh=u, ing=;, lv=ly · 零声母 o 引导',
  ...MS_SOGOU_COMMON,
};

const ABC_SPEC: ShuangpinSchemeSpec = {
  id: 'abc',
  name: '智能ABC',
  shortName: '智能ABC',
  description: 'zh=a, ch=e, sh=v · 零声母 o 引导',
  usesSemicolon: false,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, a: 'zh', e: 'ch', v: 'sh' },
  finalMap: {
    a: ['a'],
    o: ['o', 'uo'],
    e: ['e'],
    i: ['i'],
    u: ['u'],
    v: ['v'],
    b: ['ou'],
    c: ['in', 'uai'],
    d: ['ia', 'ua'],
    f: ['en'],
    g: ['eng'],
    h: ['ang'],
    j: ['an'],
    k: ['ao'],
    l: ['ai'],
    m: ['ui', 'ue', 've'],
    n: ['un'],
    p: ['uan'],
    q: ['ei'],
    r: ['iu'],
    s: ['ong', 'iong'],
    t: ['iang', 'uang'],
    w: ['ian'],
    x: ['ie'],
    y: ['ing'],
    z: ['iao'],
  },
  zeroInitialMap: {
    oa: 'a',
    ol: 'ai',
    oj: 'an',
    oh: 'ang',
    ok: 'ao',
    oe: 'e',
    oq: 'ei',
    of: 'en',
    og: 'eng',
    or: 'er',
    oo: 'o',
    ob: 'ou',
  },
  zeroInitialAliases: {},
  syllableAliases: {},
  keyHints: {
    q: 'ei',
    w: 'ian',
    e: 'ch/e',
    r: 'iu',
    t: 'iang',
    y: 'ing',
    u: 'u',
    i: 'i',
    o: 'uo/零',
    p: 'uan',
    a: 'zh/a',
    s: 'ong',
    d: 'ia/ua',
    f: 'en',
    g: 'eng',
    h: 'ang',
    j: 'an',
    k: 'ao',
    l: 'ai',
    z: 'iao',
    x: 'ie',
    c: 'in/uai',
    v: 'sh/ü',
    b: 'ou',
    n: 'un',
    m: 'ui/ue',
  },
};

const ZIGUANG_SPEC: ShuangpinSchemeSpec = {
  id: 'ziguang',
  name: '紫光双拼',
  shortName: '紫光',
  description: 'zh=u, ch=a, sh=i, ing=; · 零声母 o 引导',
  usesSemicolon: true,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, u: 'zh', a: 'ch', i: 'sh' },
  finalMap: {
    a: ['a'],
    o: ['o', 'uo'],
    e: ['e'],
    i: ['i'],
    u: ['u'],
    v: ['v'],
    b: ['iao'],
    d: ['ie'],
    f: ['ian'],
    g: ['iang', 'uang'],
    h: ['ong', 'iong'],
    j: ['iu'],
    k: ['ei'],
    l: ['uan'],
    m: ['un'],
    n: ['ui', 'ue', 've'],
    p: ['ai'],
    q: ['ao'],
    r: ['an'],
    s: ['ang'],
    t: ['eng'],
    w: ['en'],
    x: ['ia', 'ua'],
    y: ['in', 'uai'],
    z: ['ou'],
    ';': ['ing'],
  },
  zeroInitialMap: {
    oa: 'a',
    op: 'ai',
    or: 'an',
    os: 'ang',
    oq: 'ao',
    oe: 'e',
    ok: 'ei',
    ow: 'en',
    ot: 'eng',
    oj: 'er',
    oo: 'o',
    oz: 'ou',
  },
  zeroInitialAliases: {},
  syllableAliases: {},
  keyHints: {
    q: 'ao',
    w: 'en',
    e: 'e',
    r: 'an',
    t: 'eng',
    y: 'in/uai',
    u: 'zh/u',
    i: 'sh/i',
    o: 'uo/零',
    p: 'ai',
    a: 'ch/a',
    s: 'ang',
    d: 'ie',
    f: 'ian',
    g: 'iang',
    h: 'ong',
    j: 'iu',
    k: 'ei',
    l: 'uan',
    ';': 'ing',
    z: 'ou',
    x: 'ia/ua',
    c: 'c',
    v: 'ü',
    b: 'iao',
    n: 'ui/ue',
    m: 'un',
  },
};

const JIAJIA_SPEC: ShuangpinSchemeSpec = {
  id: 'jiajia',
  name: '拼音加加',
  shortName: '加加',
  description: 'zh=v, ch=u, sh=i · 零声母 o/a/e 引导',
  usesSemicolon: false,
  initialMap: { ...IDENTITY_SINGLE_INITIALS, v: 'zh', u: 'ch', i: 'sh' },
  finalMap: {
    a: ['a'],
    o: ['o', 'uo'],
    e: ['e'],
    i: ['i'],
    u: ['u'],
    v: ['v', 'ui'],
    b: ['ia', 'ua'],
    c: ['uan'],
    d: ['ao'],
    f: ['an'],
    g: ['ang'],
    h: ['iang', 'uang'],
    j: ['ian'],
    k: ['iao'],
    l: ['in'],
    m: ['ie'],
    n: ['iu'],
    p: ['ou'],
    q: ['ing'],
    r: ['en'],
    s: ['ai'],
    t: ['eng'],
    w: ['ei'],
    x: ['ue', 've', 'uai'],
    y: ['ong', 'iong'],
    z: ['un'],
  },
  zeroInitialMap: {
    oa: 'a',
    os: 'ai',
    of: 'an',
    og: 'ang',
    od: 'ao',
    oe: 'e',
    ow: 'ei',
    or: 'en',
    ot: 'eng',
    oq: 'er',
    oo: 'o',
    op: 'ou',
  },
  zeroInitialAliases: {
    aa: 'oa',
    ea: 'oa',
    as: 'os',
    es: 'os',
    af: 'of',
    ef: 'of',
    ag: 'og',
    eg: 'og',
    ad: 'od',
    ed: 'od',
    ae: 'oe',
    ee: 'oe',
    aw: 'ow',
    ew: 'ow',
    ar: 'or',
    er: 'or',
    at: 'ot',
    et: 'ot',
    aq: 'oq',
    eq: 'oq',
    ao: 'oo',
    eo: 'oo',
    ap: 'op',
    ep: 'op',
  },
  syllableAliases: {},
  keyHints: {
    q: 'ing/er',
    w: 'ei',
    e: 'e',
    r: 'en',
    t: 'eng',
    y: 'ong',
    u: 'ch/u',
    i: 'sh/i',
    o: 'uo',
    p: 'ou',
    a: 'a',
    s: 'ai',
    d: 'ao',
    f: 'an',
    g: 'ang',
    h: 'iang',
    j: 'ian',
    k: 'iao',
    l: 'in',
    z: 'un',
    x: 'ue/uai',
    c: 'uan',
    v: 'zh/ui',
    b: 'ia/ua',
    n: 'iu',
    m: 'ie',
  },
};

export const SHUANGPIN_SCHEMES: Readonly<Record<ShuangpinSchemeId, ShuangpinSchemeSpec>> = {
  xiaohe: XIAOHE_SPEC,
  zrm: ZRM_SPEC,
  microsoft: MICROSOFT_SPEC,
  sogou: SOGOU_SPEC,
  abc: ABC_SPEC,
  ziguang: ZIGUANG_SPEC,
  jiajia: JIAJIA_SPEC,
};

function normalizeRawPinyinSyllable(rawSyllable: string): string {
  return rawSyllable
    .trim()
    .toLowerCase()
    .replace(/ü/g, 'v')
    .replace(/u:/g, 'v')
    .replace(/[1-5]/g, '');
}

const PINYIN_ZERO_TO_CANONICAL_XIAOHE: Record<string, string> = {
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

function buildSyllableMapForSpec(spec: ShuangpinSchemeSpec): {
  codeToPinyin: Record<string, string[]>;
  primaryCodeToPinyin: Record<string, string[]>;
  pinyinToPrimaryCode: Map<string, string>;
  aliasToPrimary: Map<string, string>;
  validCodes: Set<string>;
} {
  const codeToPinyin: Record<string, string[]> = {};
  const primaryCodeToPinyin: Record<string, string[]> = {};
  const pinyinToPrimaryCode = new Map<string, string>();
  const aliasToPrimary = new Map<string, string>();

  for (const [alias, target] of Object.entries(spec.zeroInitialAliases)) {
    aliasToPrimary.set(alias, target);
  }
  for (const [alias, target] of Object.entries(spec.syllableAliases)) {
    aliasToPrimary.set(alias, target);
  }

  for (const [code, py] of Object.entries(spec.zeroInitialMap)) {
    codeToPinyin[code] = [py];
    primaryCodeToPinyin[code] = [py];
    if (!pinyinToPrimaryCode.has(py)) {
      pinyinToPrimaryCode.set(py, code);
    }
  }
  for (const [alias, primary] of Object.entries(spec.zeroInitialAliases)) {
    const py = spec.zeroInitialMap[primary];
    if (py) {
      codeToPinyin[alias] = [py];
    }
  }

  for (const [k1, ini] of Object.entries(spec.initialMap)) {
    for (const [k2, fins] of Object.entries(spec.finalMap)) {
      for (const f of fins) {
        const candidates = [ini + f];
        if ((ini === 'j' || ini === 'q' || ini === 'x' || ini === 'y') && f.startsWith('v') && f.length > 1) {
          candidates.push(ini + 'u' + f.slice(1));
        }
        for (const py of candidates) {
          if (STANDARD_PINYIN_SYLLABLES.has(py)) {
            const code = k1 + k2;
            if (aliasToPrimary.has(code)) continue;
            if (!codeToPinyin[code]) codeToPinyin[code] = [];
            if (!codeToPinyin[code].includes(py)) codeToPinyin[code].push(py);
            if (!primaryCodeToPinyin[code]) primaryCodeToPinyin[code] = [];
            if (!primaryCodeToPinyin[code].includes(py)) primaryCodeToPinyin[code].push(py);
            if (!pinyinToPrimaryCode.has(py)) {
              pinyinToPrimaryCode.set(py, code);
            }
          }
        }
      }
    }
  }

  for (const [alias, primary] of Object.entries(spec.syllableAliases)) {
    const pys = primaryCodeToPinyin[primary];
    if (pys && pys.length > 0) {
      codeToPinyin[alias] = [...pys];
    }
  }

  return {
    codeToPinyin,
    primaryCodeToPinyin,
    pinyinToPrimaryCode,
    aliasToPrimary,
    validCodes: new Set(Object.keys(codeToPinyin)),
  };
}

const CANONICAL_XIAOHE_TABLES = buildSyllableMapForSpec(XIAOHE_SPEC);

export class ShuangpinAdapter {
  readonly id: ShuangpinSchemeId;
  readonly spec: ShuangpinSchemeSpec;
  readonly usesSemicolon: boolean;
  readonly validKeyRegex: RegExp;
  readonly validCodeStringRegex: RegExp;
  readonly semicolonInitials: ReadonlySet<string>;
  readonly codeToPinyin: Readonly<Record<string, string[]>>;
  readonly validCodes: ReadonlySet<string>;

  private readonly aliasToPrimary: ReadonlyMap<string, string>;
  private readonly primaryToCanonical: ReadonlyMap<string, string>;
  private readonly canonicalToPrimary: ReadonlyMap<string, string>;
  private readonly pinyinToPrimaryCode: ReadonlyMap<string, string>;
  private readonly singleKeyExpansionCache = new Map<string, string[]>();

  constructor(spec: ShuangpinSchemeSpec) {
    this.id = spec.id;
    this.spec = spec;
    this.usesSemicolon = spec.usesSemicolon;
    this.validKeyRegex = spec.usesSemicolon ? /^[a-z;]$/ : /^[a-z]$/;
    this.validCodeStringRegex = spec.usesSemicolon ? /^[a-z;]+$/ : /^[a-z]+$/;

    const tables =
      spec.id === 'xiaohe' ? CANONICAL_XIAOHE_TABLES : buildSyllableMapForSpec(spec);
    this.codeToPinyin = tables.codeToPinyin;
    this.validCodes = tables.validCodes;
    this.aliasToPrimary = tables.aliasToPrimary;
    this.pinyinToPrimaryCode = tables.pinyinToPrimaryCode;

    const primaryToCanonical = new Map<string, string>();
    const canonicalToPrimary = new Map<string, string>();
    for (const [primaryCode, pys] of Object.entries(tables.primaryCodeToPinyin)) {
      const py = pys[0];
      if (!py) continue;
      const canonCode =
        PINYIN_ZERO_TO_CANONICAL_XIAOHE[py] ??
        CANONICAL_XIAOHE_TABLES.pinyinToPrimaryCode.get(py);
      if (canonCode) {
        primaryToCanonical.set(primaryCode, canonCode);
        if (!canonicalToPrimary.has(canonCode)) {
          canonicalToPrimary.set(canonCode, primaryCode);
        }
      }
    }
    this.primaryToCanonical = primaryToCanonical;
    this.canonicalToPrimary = canonicalToPrimary;

    const semiInits = new Set<string>();
    if (spec.usesSemicolon) {
      for (const code of tables.validCodes) {
        if (code[1] === ';') {
          semiInits.add(code[0]);
        }
      }
    }
    this.semicolonInitials = semiInits;
  }

  isValidCodeChar(ch: string): boolean {
    if (ch.length !== 1) return false;
    const lower = ch.toLowerCase();
    return this.validKeyRegex.test(lower);
  }

  isCodeString(seq: string): boolean {
    return seq.length > 0 && this.validCodeStringRegex.test(seq);
  }

  /**
   * Returns true if `seq` is syntactically plausible as a Chinese syllable stream in this scheme:
   * all chars belong to `validKeyRegex` and any `;` sits immediately after a `semicolonInitials` char
   * (or at an even index as the surviving orphan vowel key of a non-trailing 1-drop syllable).
   */
  hasValidSemicolonPlacement(seq: string, allowOneDropOrphan = false): boolean {
    if (!this.isCodeString(seq)) return false;
    if (!this.usesSemicolon || !seq.includes(';')) return true;
    const canHaveOrphan =
      allowOneDropOrphan && seq.length >= 5 && seq.length % 2 === 1 && !seq.endsWith(';');
    for (let i = 0; i < seq.length; i++) {
      if (seq[i] === ';') {
        const afterInit = i > 0 && this.semicolonInitials.has(seq[i - 1]);
        const validOrphan = canHaveOrphan && i % 2 === 0;
        if (!afterInit && !validOrphan) {
          return false;
        }
      }
    }
    return true;
  }

  isValidPair(pair: string): boolean {
    return pair.length === 2 && this.validCodes.has(pair);
  }

  /** Canonicalize aliases within this same scheme (e.g. Xiaohe aj->an, MS jv->jt, Jiajia aa->oa). */
  canonicalizePair(pair: string): string {
    return this.aliasToPrimary.get(pair) ?? pair;
  }

  /** Canonicalize 2-char aligned aliases inside an active-scheme string, preserving trailing odd char. */
  canonicalizeSequence(seq: string): string {
    if (this.aliasToPrimary.size === 0) return seq;
    let out = '';
    let changed = false;
    let i = 0;
    for (; i + 2 <= seq.length; i += 2) {
      const pair = seq.slice(i, i + 2);
      const canon = this.aliasToPrimary.get(pair);
      if (canon && canon !== pair) {
        out += canon;
        changed = true;
      } else {
        out += pair;
      }
    }
    if (!changed) return seq;
    if (i < seq.length) {
      out += seq.slice(i);
    }
    return out;
  }

  /** Convert an active-scheme 2-char syllable (including aliases) into canonical Xiaohe 2-char code. */
  toCanonicalPair(pair: string): string | null {
    if (pair.length !== 2) return null;
    const primary = this.aliasToPrimary.get(pair) ?? pair;
    if (this.id === 'xiaohe') {
      return this.validCodes.has(primary) ? primary : null;
    }
    return this.primaryToCanonical.get(primary) ?? null;
  }

  /** Convert a canonical Xiaohe 2-char code (including aliases like `aj`) into this scheme's primary code. */
  fromCanonicalPair(canonicalPair: string): string | null {
    if (canonicalPair.length !== 2) return null;
    const canon = CANONICAL_XIAOHE_TABLES.aliasToPrimary.get(canonicalPair) ?? canonicalPair;
    if (this.id === 'xiaohe') {
      return this.validCodes.has(canon) ? canon : null;
    }
    return this.canonicalToPrimary.get(canon) ?? null;
  }

  /** Convert an even-length active-scheme string to canonical Xiaohe; returns null if any pair is invalid. */
  toCanonicalSequence(seq: string): string | null {
    if (seq.length === 0 || seq.length % 2 !== 0) return null;
    if (this.id === 'xiaohe') {
      if (!this.isCompleteSequence(seq)) return null;
      return this.canonicalizeSequence(seq);
    }
    let out = '';
    for (let i = 0; i < seq.length; i += 2) {
      const c = this.toCanonicalPair(seq.slice(i, i + 2));
      if (!c) return null;
      out += c;
    }
    return out;
  }

  /** Convert an even-length canonical Xiaohe string to this scheme's primary string; returns null if invalid. */
  fromCanonicalSequence(canonicalSeq: string): string | null {
    if (canonicalSeq.length === 0 || canonicalSeq.length % 2 !== 0) return null;
    if (this.id === 'xiaohe') {
      const norm = CANONICAL_XIAOHE_TABLES.aliasToPrimary.size
        ? getShuangpinAdapter('xiaohe').canonicalizeSequence(canonicalSeq)
        : canonicalSeq;
      return this.isCompleteSequence(norm) ? norm : null;
    }
    let out = '';
    for (let i = 0; i < canonicalSeq.length; i += 2) {
      const pair = this.fromCanonicalPair(canonicalSeq.slice(i, i + 2));
      if (!pair) return null;
      out += pair;
    }
    return out;
  }

  /**
   * Translate mixed/spaced Xiaohe test or preset text into this scheme.
   * Whole Xiaohe sequences (or leading Xiaohe prefix followed by uppercase/ASCII suffix when
   * `translateMixedPrefix` is true) convert syllable-by-syllable; English/punctuation stays verbatim.
   */
  translateFromXiaoheText(
    xiaoheText: string,
    options?: { englishSet?: ReadonlySet<string>; isMixedStream?: boolean }
  ): string {
    if (this.id === 'xiaohe') return xiaoheText;
    const xhAdapter = getShuangpinAdapter('xiaohe');
    return xiaoheText.replace(/[a-zA-Z]+/g, (tok) => {
      if (tok !== tok.toLowerCase()) {
        // Explicit capitalized/mixed-case identifier like React / ProseMirror
        if (options?.isMixedStream) {
          // If lowercase Xiaohe prefix precedes an uppercase boundary (e.g. "woysReactxpqm")
          return tok.replace(/[a-z]+/g, (sub) => {
            if (sub.length >= 2 && sub.length % 2 === 0 && xhAdapter.isCompleteSequence(sub)) {
              return this.fromCanonicalSequence(sub) ?? sub;
            }
            return sub;
          });
        }
        return tok;
      }
      if (options?.englishSet?.has(tok)) {
        return tok;
      }
      if (tok.length % 2 === 0 && xhAdapter.isCompleteSequence(tok)) {
        return this.fromCanonicalSequence(tok) ?? tok;
      }
      return tok;
    });
  }

  getPinyinList(code: string): string[] | undefined {
    return this.codeToPinyin[code];
  }

  isCompleteSequence(seq: string): boolean {
    if (seq.length === 0 || seq.length % 2 !== 0) return false;
    for (let i = 0; i < seq.length; i += 2) {
      if (!this.validCodes.has(seq.slice(i, i + 2))) return false;
    }
    return true;
  }

  hasIllegalPair(seq: string): boolean {
    for (let i = 0; i + 2 <= seq.length; i += 2) {
      if (!this.validCodes.has(seq.slice(i, i + 2))) return true;
    }
    return false;
  }

  expandSingleKey(ch: string): string[] {
    const lower = ch.toLowerCase();
    if (!this.validKeyRegex.test(lower)) return [];
    const cached = this.singleKeyExpansionCache.get(lower);
    if (cached) return cached;

    const seen = new Set<string>();
    const out: string[] = [];
    for (const code of this.validCodes) {
      if (code[0] === lower || code[1] === lower) {
        const primary = this.canonicalizePair(code);
        if (!seen.has(primary)) {
          seen.add(primary);
          out.push(primary);
        }
      }
    }
    this.singleKeyExpansionCache.set(lower, out);
    return out;
  }

  findValidOneDropPositions(seq: string): number[] {
    if (seq.length < 3 || seq.length % 2 !== 1 || !this.validCodeStringRegex.test(seq)) {
      return [];
    }
    const L = (seq.length + 1) >> 1;
    const positions: number[] = [];
    for (let k = 0; k < L; k++) {
      const pre = seq.slice(0, 2 * k);
      if (pre.length > 0 && !this.isCompleteSequence(pre)) continue;
      const suf = seq.slice(2 * k + 1);
      if (suf.length > 0 && !this.isCompleteSequence(suf)) continue;
      if (this.expandSingleKey(seq[2 * k]).length === 0) continue;
      positions.push(k);
    }
    return positions;
  }

  pinyinToCode(rawSyllable: string): string | null {
    const py = normalizeRawPinyinSyllable(rawSyllable);
    if (!py) return null;
    const direct = this.pinyinToPrimaryCode.get(py);
    if (direct) return direct;
    // Normalize j/q/x/y + v -> u
    if (/^[jqxy]v/.test(py)) {
      return this.pinyinToPrimaryCode.get(py[0] + 'u' + py.slice(2)) ?? null;
    }
    return null;
  }

  pinyinListToCode(syllables: string[]): string | null {
    let out = '';
    for (const s of syllables) {
      const code = this.pinyinToCode(s);
      if (!code) return null;
      out += code;
    }
    return out;
  }
}

export interface InputSchemeMeta {
  id: InputSchemeId;
  name: string;
  shortName: string;
  description: string;
  usesSemicolon: boolean;
  keyHints: Record<string, string>;
}

export const INPUT_SCHEME_META: Readonly<Record<InputSchemeId, InputSchemeMeta>> = {
  ...SHUANGPIN_SCHEMES,
  quanpin: {
    id: 'quanpin',
    name: '全拼 (Quanpin)',
    shortName: '全拼',
    description: '标准全拼（支持变长音节自动切分、隔音符 \' 与中英混输）',
    usesSemicolon: false,
    keyHints: {},
  },
};

const ADAPTER_CACHE = new Map<ShuangpinSchemeId, ShuangpinAdapter>();

export function getShuangpinAdapter(
  scheme: InputSchemeId = 'xiaohe'
): ShuangpinAdapter {
  const resolved: ShuangpinSchemeId = isShuangpinSchemeId(scheme) ? scheme : 'xiaohe';
  let adapter = ADAPTER_CACHE.get(resolved);
  if (!adapter) {
    adapter = new ShuangpinAdapter(SHUANGPIN_SCHEMES[resolved]);
    ADAPTER_CACHE.set(resolved, adapter);
  }
  return adapter;
}

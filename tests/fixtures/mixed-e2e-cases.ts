export type MixedCaseCategory =
  | 'daily-mixed'
  | 'bilingual-homographs'
  | 'code-and-paths'
  | 'mixed-with-typos'
  | 'unspaced-continuous'
  | 'punctuation-mixed';

export interface MixedE2ECase {
  id: string;
  category: MixedCaseCategory;
  /** Raw keystrokes typed sequentially (Xiaohe Shuangpin + English + ASCII punctuation, no Shift needed) */
  typed: string;
  /** Ideal expected output on screen */
  expected: string;
  /** Whether this case is strictly asserted in CI baseline */
  baselinePassing: boolean;
  /** Optional simulated webpage context summary/heading to test Layer 0 + Layer 2 */
  pageHeading?: string;
  note?: string;
}

export interface MixedBackspaceE2ECase {
  id: string;
  /** Sequence of keys: single characters or '{Backspace}' */
  keys: string[];
  expected: string;
  baselinePassing: boolean;
  note?: string;
}

export const MIXED_E2E_CASES: MixedE2ECase[] = [
  // === 1. Daily Work & Chat Mixed Chinese + English (日常办公与技术沟通混输) ===
  {
    id: 'daily-01',
    category: 'daily-mixed',
    typed: 'jbtm xxwu sjdm kdhv review vege PR',
    expected: '今天下午三点开会 review 这个 PR',
    baselinePassing: true,
  },
  {
    id: 'daily-02',
    category: 'daily-mixed',
    typed: 'wo ghba ddma push dc main ffvi le',
    expected: '我刚把代码 push 到 main 分支了',
    baselinePassing: true,
  },
  {
    id: 'daily-03',
    category: 'daily-mixed',
    typed: 'ni kjyixx vege issue de comment',
    expected: '你看一下这个 issue 的 comment',
    baselinePassing: true,
  },
  {
    id: 'daily-04',
    category: 'daily-mixed',
    typed: 'womf ys react he typescript kdfa qmdr',
    expected: '我们用 React 和 TypeScript 开发前端',
    baselinePassing: true,
  },
  {
    id: 'daily-05',
    category: 'daily-mixed',
    typed: 'ba jpkz de timeout tnda yidm',
    expected: '把接口的 timeout 调大一点',
    baselinePassing: true,
  },
  {
    id: 'daily-06',
    category: 'daily-mixed',
    typed: 'vege api fjhv de json geui budv',
    expected: '这个 API 返回的 JSON 格式不对',
    baselinePassing: true,
  },
  {
    id: 'daily-07',
    category: 'daily-mixed',
    typed: 'xm zd local pcyibm test zd deploy',
    expected: '先在 local 跑一遍 test 再 deploy',
    baselinePassing: true,
  },
  {
    id: 'daily-08',
    category: 'daily-mixed',
    typed: 'bhwo check yixx vege config wfjm',
    expected: '帮我 check 一下这个 config 文件',
    baselinePassing: true,
  },
  {
    id: 'daily-09',
    category: 'daily-mixed',
    typed: 'ghcd de build uibd le,kjyixx log',
    expected: '刚才的 build 失败了，看一下 log',
    baselinePassing: true,
  },
  {
    id: 'daily-10',
    category: 'daily-mixed',
    typed: 'ba yshu de profile cydc cache li',
    expected: '把用户的 profile 存到 cache 里',
    baselinePassing: true,
  },
  {
    id: 'daily-11',
    category: 'daily-mixed',
    typed: 'wo fale yige doc lmjp zd slack li',
    expected: '我发了一个 doc 链接在 Slack 里',
    baselinePassing: true,
  },
  {
    id: 'daily-12',
    category: 'daily-mixed',
    typed: 'mktm zcuh sync yixx roadmap',
    expected: '明天早上 sync 一下 roadmap',
    baselinePassing: true,
  },

  // === 2. Bilingual Homograph Disambiguation (双语同形词双向消歧) ===
  {
    id: 'homo-01',
    category: 'bilingual-homographs',
    typed: 'name womf xmzd kdui ba',
    expected: '那么我们现在开始吧',
    baselinePassing: true,
  },
  {
    id: 'homo-02',
    category: 'bilingual-homographs',
    typed: 'ba user de name gd yixx',
    expected: '把 user 的 name 改一下',
    baselinePassing: true,
  },
  {
    id: 'homo-03',
    category: 'bilingual-homographs',
    typed: 'vege code yz hfdo bug',
    expected: '这个 code 有很多 bug',
    baselinePassing: true,
  },
  {
    id: 'homo-04',
    category: 'bilingual-homographs',
    typed: 'nide daan ui code',
    expected: '你的答案是错的',
    baselinePassing: true,
  },
  {
    id: 'homo-05',
    category: 'bilingual-homographs',
    typed: 'vege ui ueji hf hckj',
    expected: '这个 UI 设计很好看',
    baselinePassing: true,
  },
  {
    id: 'homo-06',
    category: 'bilingual-homographs',
    typed: 'bfdi ai moxk pcde hfkk',
    expected: '本地 AI 模型跑得很快',
    baselinePassing: true,
  },
  {
    id: 'homo-07',
    category: 'bilingual-homographs',
    typed: 'wo ai ni vsgo',
    expected: '我爱你中国',
    baselinePassing: true,
  },
  {
    id: 'homo-08',
    category: 'bilingual-homographs',
    typed: 'womf ys go yuyj xp hzdr',
    expected: '我们用 Go 语言写后端',
    baselinePassing: true,
  },
  {
    id: 'homo-09',
    category: 'bilingual-homographs',
    typed: 'wo kj go le vege wfdh',
    expected: '我看过了这个文档',
    baselinePassing: true,
  },
  {
    id: 'homo-10',
    category: 'bilingual-homographs',
    typed: 'womf like qu xqfu vege wfti',
    expected: '我们立刻去修复这个问题',
    baselinePassing: true,
  },
  {
    id: 'homo-11',
    category: 'bilingual-homographs',
    typed: 'vege annq looks like a link',
    expected: '这个按钮 looks like a link',
    baselinePassing: true,
  },
  {
    id: 'homo-12',
    category: 'bilingual-homographs',
    typed: 'ba mock data irgw zujm',
    expected: '把 mock data 传给组件',
    baselinePassing: true,
  },

  // === 3. Code Identifiers, Paths, Versions & CLI Commands in Chinese (代码标识符/路径/命令混输) ===
  {
    id: 'code-01',
    category: 'code-and-paths',
    typed: 'qk jmia src/core/decoder.ts wfjm',
    expected: '请检查 src/core/decoder.ts 文件',
    baselinePassing: true,
  },
  {
    id: 'code-02',
    category: 'code-and-paths',
    typed: 'womf zd v0.2.1 bjbf xqfu le vege bug',
    expected: '我们在 v0.2.1 版本修复了这个 bug',
    baselinePassing: true,
  },
  {
    id: 'code-03',
    category: 'code-and-paths',
    typed: 'dnys useEffect he useState grli vltd',
    expected: '调用 useEffect 和 useState 管理状态',
    baselinePassing: true,
  },
  {
    id: 'code-04',
    category: 'code-and-paths',
    typed: 'yyxk npm run build dabc kovj',
    expected: '运行 npm run build 打包扩展',
    baselinePassing: true,
  },
  {
    id: 'code-05',
    category: 'code-and-paths',
    typed: 'ba user_id he created_at jxdc bnli',
    expected: '把 user_id 和 created_at 加到表里',
    baselinePassing: true,
  },
  {
    id: 'code-06',
    category: 'code-and-paths',
    typed: 'jmia yixx ctx he req de lwxk',
    expected: '检查一下 ctx 和 req 的类型',
    baselinePassing: true,
  },
  {
    id: 'code-07',
    category: 'code-and-paths',
    typed: 'zd github uh tiyige pr',
    expected: '在 GitHub 上提一个 pr',
    baselinePassing: true,
  },
  {
    id: 'code-08',
    category: 'code-and-paths',
    typed: 'ys git diff dvbi yixx gdds',
    expected: '用 git diff 对比一下改动',
    baselinePassing: true,
  },
  {
    id: 'code-09',
    category: 'code-and-paths',
    typed: 'vege function fjhv null ho undefined',
    expected: '这个 function 返回 null 或 undefined',
    baselinePassing: true,
  },
  {
    id: 'code-10',
    category: 'code-and-paths',
    typed: 'zd chrome he Edge uh ceui yixx',
    expected: '在 Chrome 和 Edge 上测试一下',
    baselinePassing: true,
  },

  // === 4. Mixed Chinese + English with Realistic English Typos (混输 + 英文拼写误触) ===
  {
    id: 'mtypo-01',
    category: 'mixed-with-typos',
    typed: 'vege funciton yz yige bug',
    expected: '这个 function 有一个 bug',
    baselinePassing: true,
  },
  {
    id: 'mtypo-02',
    category: 'mixed-with-typos',
    typed: 'womf ys raect he typescrpit xpddma',
    expected: '我们用 React 和 TypeScript 写代码',
    baselinePassing: true,
  },
  {
    id: 'mtypo-03',
    category: 'mixed-with-typos',
    typed: 'xuyc yzhx yixx perfomance he latnecy',
    expected: '需要优化一下 performance 和 latency',
    baselinePassing: true,
  },
  {
    id: 'mtypo-04',
    category: 'mixed-with-typos',
    typed: 'qk jmia enviroment li de config',
    expected: '请检查 environment 里的 config',
    baselinePassing: true,
  },
  {
    id: 'mtypo-05',
    category: 'mixed-with-typos',
    typed: 'kjyixx keybaord de langauge uevi',
    expected: '看一下 keyboard 的 language 设置',
    baselinePassing: true,
  },
  {
    id: 'mtypo-06',
    category: 'mixed-with-typos',
    typed: 'dmji vege buttton tijn commmit',
    expected: '点击这个 button 提交 commit',
    baselinePassing: true,
  },
  {
    id: 'mtypo-07',
    category: 'mixed-with-typos',
    typed: 'ba docment fagw wo kjyixx',
    expected: '把 document 发给我看一下',
    baselinePassing: true,
  },
  {
    id: 'mtypo-08',
    category: 'mixed-with-typos',
    typed: 'vege probem hf diffrent le',
    expected: '这个 problem 很 different 了',
    baselinePassing: true,
  },

  // === 5. Unspaced Continuous Xiaohe & Zero-Space Code-Switching (无空格连打与中文同音词) ===
  {
    id: 'cont-01',
    category: 'unspaced-continuous',
    typed: 'wojbtmysxnheulpbxpddma',
    expected: '我今天用小鹤双拼写代码',
    baselinePassing: true,
  },
  {
    id: 'cont-02',
    category: 'unspaced-continuous',
    typed: 'vegeuurufadetiyjfwihlqih',
    expected: '这个输入法的体验非常流畅',
    baselinePassing: true,
  },
  {
    id: 'cont-03',
    category: 'unspaced-continuous',
    typed: 'woysReactxpqmdr',
    expected: '我用 React 写前端',
    baselinePassing: true,
  },
  {
    id: 'cont-04',
    category: 'unspaced-continuous',
    typed: 'zdChromeliceuiyixx',
    expected: '在 Chrome 里测试一下',
    baselinePassing: true,
  },
  {
    id: 'cont-05',
    category: 'unspaced-continuous',
    typed: 'xmzduurufadevingigdubugz',
    expected: '现在输入法的智能程度不够',
    baselinePassing: true,
  },
  {
    id: 'cont-06',
    category: 'unspaced-continuous',
    typed: 'jqxlpbxpjmiayiyhyiviiuxm',
    expected: '就像拼写检查一样一直出现',
    baselinePassing: true,
  },
  {
    id: 'cont-07',
    category: 'unspaced-continuous',
    typed: 'djzihecizukeyihyhefhzdlpbnli',
    expected: '单字和词组可以混合放在列表里',
    baselinePassing: true,
  },
  {
    id: 'cont-08',
    category: 'unspaced-continuous',
    typed: 'xuycisgzvedrddmadeglbnpmyiloji',
    expected: '需要重构这段代码的光标偏移逻辑',
    baselinePassing: true,
  },

  // === 6. Mixed Chinese + English with Auto-Punctuation (混输标点自适应) ===
  {
    id: 'punct-01',
    category: 'punctuation-mixed',
    typed: 'nihc,qkwf vege api zfmeys?',
    expected: '你好，请问这个 API 怎么用？',
    baselinePassing: true,
  },
  {
    id: 'punct-02',
    category: 'punctuation-mixed',
    typed: 'rugo build uibd le,jq kjyixx error log.',
    expected: '如果 build 失败了，就看一下 error log.',
    baselinePassing: true,
    note: 'ASCII dot immediately after English word stays "." so file extensions/domains work seamlessly',
  },
  {
    id: 'punct-03',
    category: 'punctuation-mixed',
    typed: 'wwufme Next.js de yemm jxzd vememj?',
    expected: '为什么 Next.js 的页面加载这么慢？',
    baselinePassing: true,
  },
  {
    id: 'punct-04',
    category: 'punctuation-mixed',
    typed: 'mwwfti,wo mauh gdwj!',
    expected: '没问题，我马上改完！',
    baselinePassing: true,
  },
  {
    id: 'punct-05',
    category: 'punctuation-mixed',
    typed: 'qk jmia v1.0.2 bjbf,kjkj hdyzmwyz bug.',
    expected: '请检查 v1.0.2 版本，看看还有没有 bug.',
    baselinePassing: true,
  },
  {
    id: 'punct-06',
    category: 'punctuation-mixed',
    typed: 'hcde,na womf xmys ollama pc,vihz zdqp gemini nano.',
    expected: '好的，那我们先用 Ollama 跑，之后再切 Gemini Nano.',
    baselinePassing: true,
    pageHeading: 'Ollama vs Gemini Nano 本地模型评测',
  },
  {
    id: 'punct-07',
    category: 'punctuation-mixed',
    typed: 'vege api yijk xqfu hcle.',
    expected: '这个 API 已经修复好了。',
    baselinePassing: true,
  },
];

export const MIXED_BACKSPACE_E2E_CASES: MixedBackspaceE2ECase[] = [
  {
    id: 'mbs-01',
    keys: [
      ...'womf ys reat',
      '{Backspace}',
      '{Backspace}',
      ...'act xpddma',
    ],
    expected: '我们用 React 写代码',
    baselinePassing: true,
  },
  {
    id: 'mbs-02',
    keys: [
      ...'vege b',
      '{Backspace}',
      ...'bug',
    ],
    expected: '这个 bug',
    baselinePassing: true,
  },
  {
    id: 'mbs-03',
    keys: [
      ...'ba user ',
      't', // ghost key only
      '{Backspace}',
      ...'de name gd yixx',
    ],
    expected: '把 user 的 name 改一下',
    baselinePassing: true,
  },
  {
    id: 'mbs-04',
    keys: [
      ...'womf ',
      ...'x', // ghost key
      '{Backspace}',
      ...'ys React',
    ],
    expected: '我们用 React',
    baselinePassing: true,
  },
  {
    id: 'mbs-05',
    keys: [
      ...'vege api fjhv ',
      ...'jso',
      '{Backspace}',
      ...'on',
    ],
    expected: '这个 API 返回 JSON',
    baselinePassing: true,
  },
  {
    id: 'mbs-06',
    keys: [
      ...'qk jmia ',
      ...'srx',
      '{Backspace}',
      ...'c/core/decoder.ts',
    ],
    expected: '请检查 src/core/decoder.ts',
    baselinePassing: true,
  },
];

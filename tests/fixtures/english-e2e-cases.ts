export type EnglishCaseCategory =
  | 'clean'
  | 'identifiers'
  | 'transposition'
  | 'missing-char'
  | 'extra-char'
  | 'mixed-with-typos';

export interface EnglishE2ECase {
  id: string;
  category: EnglishCaseCategory;
  /** Raw characters typed sequentially by the user */
  typed: string;
  /** Ideal expected output on screen */
  expected: string;
  /** Whether this case already passes on current baseline (strictly asserted in CI) */
  baselinePassing: boolean;
  note?: string;
}

export interface BackspaceE2ECase {
  id: string;
  /** Sequence of keys: single characters or '{Backspace}' */
  keys: string[];
  expected: string;
}

export const ENGLISH_E2E_CASES: EnglishE2ECase[] = [
  // === A. Clean Everyday English ===
  {
    id: 'clean-01',
    category: 'clean',
    typed: 'i think this is a good idea',
    expected: 'i think this is a good idea',
    baselinePassing: true,
  },
  {
    id: 'clean-02',
    category: 'clean',
    typed: 'I think this is a good idea.',
    expected: 'I think this is a good idea.',
    baselinePassing: true,
  },
  {
    id: 'clean-03',
    category: 'clean',
    typed: 'please send me the code before you go',
    expected: 'please send me the code before you go',
    baselinePassing: true,
  },
  {
    id: 'clean-04',
    category: 'clean',
    typed: 'we need to fix this bug on the main page',
    expected: 'we need to fix this bug on the main page',
    baselinePassing: true,
  },
  {
    id: 'clean-05',
    category: 'clean',
    typed: 'he made a new file and put it in the folder',
    expected: 'he made a new file and put it in the folder',
    baselinePassing: false,
    note: '"folder" missing from 12k movie lexicon -> hijacked to 佛来而',
  },
  {
    id: 'clean-06',
    category: 'clean',
    typed: 'do you like the dark mode or light mode?',
    expected: 'do you like the dark mode or light mode?',
    baselinePassing: true,
  },
  {
    id: 'clean-07',
    category: 'clean',
    typed: 'can you check if the node server is done',
    expected: 'can you check if the node server is done',
    baselinePassing: true,
  },
  {
    id: 'clean-08',
    category: 'clean',
    typed: 'the data on this side looks fine to me',
    expected: 'the data on this side looks fine to me',
    baselinePassing: true,
  },
  {
    id: 'clean-09',
    category: 'clean',
    typed: 'let me know what time we should meet tomorrow',
    expected: 'let me know what time we should meet tomorrow',
    baselinePassing: true,
  },
  {
    id: 'clean-10',
    category: 'clean',
    typed: 'please check line 42 in src/core/decoder.ts',
    expected: 'please check line 42 in src/core/decoder.ts',
    baselinePassing: false,
    note: 'slash/dot splits clause; "src"->"算c", "decoder"->"的错的r。ts"',
  },
  {
    id: 'clean-11',
    category: 'clean',
    typed: 'what is the default path for this config file?',
    expected: 'what is the default path for this config file?',
    baselinePassing: false,
    note: '"default"->"de fault" (mixed-token split) & fullwidth ？ triggered by zh segment',
  },
  {
    id: 'clean-12',
    category: 'clean',
    typed: 'sorry, I did not see your message until now',
    expected: 'sorry, I did not see your message until now',
    baselinePassing: true,
  },
  {
    id: 'clean-13',
    category: 'clean',
    typed: "don't worry, it's not a big deal",
    expected: "don't worry, it's not a big deal",
    baselinePassing: true,
  },
  {
    id: 'clean-14',
    category: 'clean',
    typed: "we're going to release v0.2.0 today",
    expected: "we're going to release v0.2.0 today",
    baselinePassing: false,
    note: 'apostrophe commits clause; trailing "re" hijacked to 热',
  },
  {
    id: 'clean-15',
    category: 'clean',
    typed: 'to be or not to be, that is the question',
    expected: 'to be or not to be, that is the question',
    baselinePassing: true,
  },

  // === B. Short Tokens, Abbreviations & Code Identifiers ===
  {
    id: 'ident-01',
    category: 'identifiers',
    typed: 'npm run build and npm test',
    expected: 'npm run build and npm test',
    baselinePassing: true,
  },
  {
    id: 'ident-02',
    category: 'identifiers',
    typed: 'check ctx req res btn cfg',
    expected: 'check ctx req res btn cfg',
    baselinePassing: false,
    note: 'odd-len/short tech tokens req/res/cfg hijacked by Xiaohe (热q/热s/岑)',
  },
  {
    id: 'ident-03',
    category: 'identifiers',
    typed: 'fix pr in ci cd pipeline',
    expected: 'fix pr in ci cd pipeline',
    baselinePassing: false,
    note: 'ci/cd hijacked to 此才; pr auto-uppercased to PR',
  },
  {
    id: 'ident-04',
    category: 'identifiers',
    typed: 'use git diff to check src dir',
    expected: 'use git diff to check src dir',
    baselinePassing: false,
    note: 'diff/src/dir missing from 12k lexicon -> 地分/算c/地',
  },
  {
    id: 'ident-05',
    category: 'identifiers',
    typed: 'myVar fooBar baz_qux test123',
    expected: 'myVar fooBar baz_qux test123',
    baselinePassing: false,
    note: 'underscore splits baz_qux -> 把z_去x',
  },
  {
    id: 'ident-06',
    category: 'identifiers',
    typed: 'ok thx pls lmk asap',
    expected: 'ok thx pls lmk asap',
    baselinePassing: false,
    note: 'thx->堂x, lmk->联k, ok->OK',
  },

  // === C. Transposition Typos (字符错位) ===
  {
    id: 'trans-01',
    category: 'transposition',
    typed: 'we use raect and typescrpit in chorme',
    expected: 'we use React and TypeScript in Chrome',
    baselinePassing: true,
  },
  {
    id: 'trans-02',
    category: 'transposition',
    typed: 'low latnecy is important',
    expected: 'low latency is important',
    baselinePassing: true,
  },
  {
    id: 'trans-03',
    category: 'transposition',
    typed: 'teh quick brown fox',
    expected: 'the quick brown fox',
    baselinePassing: false,
    note: '3-letter transposition "teh" hijacked to 特h instead of staying/fixing to "the"',
  },
  {
    id: 'trans-04',
    category: 'transposition',
    typed: 'i will recieve the mesage tomorrow',
    expected: 'i will receive the message tomorrow',
    baselinePassing: true,
  },
  {
    id: 'trans-05',
    category: 'transposition',
    typed: 'becuase this funciton has a bug',
    expected: 'because this function has a bug',
    baselinePassing: true,
  },
  {
    id: 'trans-06',
    category: 'transposition',
    typed: 'the keybaord langauge setting',
    expected: 'the keyboard language setting',
    baselinePassing: false,
    note: '"keyboard" missing from 12k movie lexicon',
  },
  {
    id: 'trans-07',
    category: 'transposition',
    typed: 'please improt the moduel',
    expected: 'please import the module',
    baselinePassing: false,
    note: '"moduel" chopped by solveMixedTokenHypothesis into 模 duel',
  },
  {
    id: 'trans-08',
    category: 'transposition',
    typed: 'come wiht me to the office',
    expected: 'come with me to the office',
    baselinePassing: false,
    note: '4-letter transposition "wiht" intentionally preserved raw (not overwritten) under len>=5 guard',
  },

  // === D. Missing-Char Typos (漏打字符) ===
  {
    id: 'miss-01',
    category: 'missing-char',
    typed: 'prosemiror editor works well',
    expected: 'ProseMirror editor works well',
    baselinePassing: true,
  },
  {
    id: 'miss-02',
    category: 'missing-char',
    typed: 'this is a diffrent probem',
    expected: 'this is a different problem',
    baselinePassing: true,
  },
  {
    id: 'miss-03',
    category: 'missing-char',
    typed: 'we shoud check the docment',
    expected: 'we should check the document',
    baselinePassing: true,
  },
  {
    id: 'miss-04',
    category: 'missing-char',
    typed: 'perfomance improvment in this version',
    expected: 'performance improvement in this version',
    baselinePassing: true,
  },
  {
    id: 'miss-05',
    category: 'missing-char',
    typed: 'check the enviroment config',
    expected: 'check the environment config',
    baselinePassing: false,
    note: '"config" missing from 12k lexicon -> 错嫩成',
  },
  {
    id: 'miss-06',
    category: 'missing-char',
    typed: 'the keybord sentnce test',
    expected: 'the keyboard sentence test',
    baselinePassing: false,
    note: '"keyboard" missing from 12k lexicon (sentnce -> sentence passed)',
  },
  {
    id: 'miss-07',
    category: 'missing-char',
    typed: 'here is a simpl exmple',
    expected: 'here is a simple example',
    baselinePassing: true,
  },

  // === E. Extra / Wrong-Char Typos (多打/误触字符) ===
  {
    id: 'extra-01',
    category: 'extra-char',
    typed: 'this is a goood idea',
    expected: 'this is a good idea',
    baselinePassing: true,
  },
  {
    id: 'extra-02',
    category: 'extra-char',
    typed: 'a reallly nice feature',
    expected: 'a really nice feature',
    baselinePassing: true,
  },
  {
    id: 'extra-03',
    category: 'extra-char',
    typed: 'click the buttton to commmit',
    expected: 'click the button to commit',
    baselinePassing: false,
    note: '"commmit" chopped by solveMixedTokenHypothesis into 错面 mit',
  },
  {
    id: 'extra-04',
    category: 'extra-char',
    typed: 'chekc the inpuut value',
    expected: 'check the input value',
    baselinePassing: true,
  },

  // === F. Mixed Chinese + English with Typos ===
  {
    id: 'mixed-01',
    category: 'mixed-with-typos',
    typed: 'womf ys raect he typescrpit xpddma',
    expected: '我们用 React 和 TypeScript 写代码',
    baselinePassing: false,
    note: '"he" sandwiched between two EN words (React ... TypeScript) gets double EN transition bonus -> stays "he" instead of 和',
  },
  {
    id: 'mixed-02',
    category: 'mixed-with-typos',
    typed: 'vege funciton yz yige bug',
    expected: '这个 function 有一个 bug',
    baselinePassing: false,
    note: '"bu" decoded as 不 (zh) -> trailing "g" trapped in ghostKey ("有一个不" + ghost "g")',
  },
  {
    id: 'mixed-03',
    category: 'mixed-with-typos',
    typed: 'ba user de name gd yixx',
    expected: '把 user 的 name 改一下',
    baselinePassing: false,
    note: '"gd" decoded as 该 (instead of 改) and Layer 2 did not flip "name" because right cue expected 改一下',
  },
];

export const BACKSPACE_E2E_CASES: BackspaceE2ECase[] = [
  {
    id: 'bs-01',
    keys: [
      ...'i thnik',
      '{Backspace}',
      '{Backspace}',
      '{Backspace}',
      ...'ink this is good',
    ],
    expected: 'i think this is good',
  },
  {
    id: 'bs-02',
    keys: [
      ...'hello wrold',
      '{Backspace}',
      '{Backspace}',
      '{Backspace}',
      '{Backspace}',
      ...'orld!',
    ],
    expected: 'hello world!',
  },
  {
    id: 'bs-03',
    keys: [
      ...'this is ',
      '{Backspace}',
      ' ',
      ...'a test',
    ],
    expected: 'this is a test',
  },
  {
    id: 'bs-04',
    keys: [
      ...'check ',
      't', // ghost key only
      '{Backspace}', // clears ghost key cleanly without deleting space
      ...'my code',
    ],
    expected: 'check my code',
  },
];

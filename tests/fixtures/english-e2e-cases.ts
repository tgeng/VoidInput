export type EnglishCaseCategory =
  | 'clean'
  | 'identifiers'
  | 'transposition'
  | 'missing-char'
  | 'extra-char'
  | 'technical-prose'
  | 'workplace-everyday'
  | 'rare-word-protection'
  | 'extended-typos'
  | 'space-signal'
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
    baselinePassing: true,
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
    baselinePassing: true,
    note: 'slash/dot splits clause; "src"->"算c", "decoder"->"的错的r。ts"',
  },
  {
    id: 'clean-11',
    category: 'clean',
    typed: 'what is the default path for this config file?',
    expected: 'what is the default path for this config file?',
    baselinePassing: true,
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
    baselinePassing: true,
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
    baselinePassing: true,
    note: 'odd-len/short tech tokens req/res/cfg hijacked by Xiaohe (热q/热s/岑)',
  },
  {
    id: 'ident-03',
    category: 'identifiers',
    typed: 'fix pr in ci cd pipeline',
    expected: 'fix pr in ci cd pipeline',
    baselinePassing: true,
    note: 'ci/cd hijacked to 此才; pr auto-uppercased to PR',
  },
  {
    id: 'ident-04',
    category: 'identifiers',
    typed: 'use git diff to check src dir',
    expected: 'use git diff to check src dir',
    baselinePassing: true,
    note: 'diff/src/dir missing from 12k lexicon -> 地分/算c/地',
  },
  {
    id: 'ident-05',
    category: 'identifiers',
    typed: 'myVar fooBar baz_qux test123',
    expected: 'myVar fooBar baz_qux test123',
    baselinePassing: true,
    note: 'underscore splits baz_qux -> 把z_去x',
  },
  {
    id: 'ident-06',
    category: 'identifiers',
    typed: 'ok thx pls lmk asap',
    expected: 'ok thx pls lmk asap',
    baselinePassing: true,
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
    baselinePassing: true,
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
    baselinePassing: true,
    note: '"keyboard" missing from 12k movie lexicon',
  },
  {
    id: 'trans-07',
    category: 'transposition',
    typed: 'please improt the moduel',
    expected: 'please import the module',
    baselinePassing: true,
    note: '"moduel" chopped by solveMixedTokenHypothesis into 模 duel',
  },
  {
    id: 'trans-08',
    category: 'transposition',
    typed: 'come wiht me to the office',
    expected: 'come with me to the office',
    baselinePassing: true,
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
    baselinePassing: true,
    note: '"config" missing from 12k lexicon -> 错嫩成',
  },
  {
    id: 'miss-06',
    category: 'missing-char',
    typed: 'the keybord sentnce test',
    expected: 'the keyboard sentence test',
    baselinePassing: true,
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
    baselinePassing: true,
    note: '"commmit" chopped by solveMixedTokenHypothesis into 错面 mit',
  },
  {
    id: 'extra-04',
    category: 'extra-char',
    typed: 'chekc the inpuut value',
    expected: 'check the input value',
    baselinePassing: true,
  },

  // === F. Pure English Technical & Engineering Prose (12) ===
  {
    id: 'tech-01',
    category: 'technical-prose',
    typed: 'Please validate the database schema before deploying the migration.',
    expected: 'Please validate the database schema before deploying the migration.',
    baselinePassing: true,
  },
  {
    id: 'tech-02',
    category: 'technical-prose',
    typed: 'Our asynchronous middleware makes every webhook endpoint idempotent.',
    expected: 'Our asynchronous middleware makes every webhook endpoint idempotent.',
    baselinePassing: true,
  },
  {
    id: 'tech-03',
    category: 'technical-prose',
    typed: 'We migrated the monorepo to Kubernetes with automated rollback and telemetry.',
    expected: 'We migrated the monorepo to Kubernetes with automated rollback and telemetry.',
    baselinePassing: true,
  },
  {
    id: 'tech-04',
    category: 'technical-prose',
    typed: 'Deterministic serialization avoids flaky benchmarks across distributed runtimes.',
    expected: 'Deterministic serialization avoids flaky benchmarks across distributed runtimes.',
    baselinePassing: true,
  },
  {
    id: 'tech-05',
    category: 'technical-prose',
    typed: 'Add debouncing and pagination to eliminate rendering bottlenecks.',
    expected: 'Add debouncing and pagination to eliminate rendering bottlenecks.',
    baselinePassing: true,
  },
  {
    id: 'tech-06',
    category: 'technical-prose',
    typed: 'After refactoring the codebase, observability and maintainability improved.',
    expected: 'After refactoring the codebase, observability and maintainability improved.',
    baselinePassing: true,
  },
  {
    id: 'tech-07',
    category: 'technical-prose',
    typed: 'Quantization reduces memory footprint during local inference without hurting logits.',
    expected: 'Quantization reduces memory footprint during local inference without hurting logits.',
    baselinePassing: true,
  },
  {
    id: 'tech-08',
    category: 'technical-prose',
    typed: 'Immutable snapshots and checksums protect persisted payloads from corruption.',
    expected: 'Immutable snapshots and checksums protect persisted payloads from corruption.',
    baselinePassing: true,
  },
  {
    id: 'tech-09',
    category: 'technical-prose',
    typed: 'The orchestrator handles failover and autoscaling for stateless microservices.',
    expected: 'The orchestrator handles failover and autoscaling for stateless microservices.',
    baselinePassing: true,
  },
  {
    id: 'tech-10',
    category: 'technical-prose',
    typed: 'Heuristics alone cannot prevent hallucinations, so we calibrate softmax confidence.',
    expected: 'Heuristics alone cannot prevent hallucinations, so we calibrate softmax confidence.',
    baselinePassing: true,
  },
  {
    id: 'tech-11',
    category: 'technical-prose',
    typed: 'Deprecation warnings help downstream teams migrate away from legacy polyfills.',
    expected: 'Deprecation warnings help downstream teams migrate away from legacy polyfills.',
    baselinePassing: true,
  },
  {
    id: 'tech-12',
    category: 'technical-prose',
    typed: 'Check the Dockerfile, lockfile, and changelog before cutting a prerelease.',
    expected: 'Check the Dockerfile, lockfile, and changelog before cutting a prerelease.',
    baselinePassing: true,
  },

  // === G. Pure English Workplace, Email & Everyday Writing (12) ===
  {
    id: 'work-01',
    category: 'workplace-everyday',
    typed: "I've shared the updated roadmap with all stakeholders before Monday's standup.",
    expected: "I've shared the updated roadmap with all stakeholders before Monday's standup.",
    baselinePassing: true,
  },
  {
    id: 'work-02',
    category: 'workplace-everyday',
    typed: "They're streamlining onboarding workflows so new teammates can ramp up faster.",
    expected: "They're streamlining onboarding workflows so new teammates can ramp up faster.",
    baselinePassing: true,
  },
  {
    id: 'work-03',
    category: 'workplace-everyday',
    typed: "It shouldn't take more than 15 minutes to review the quarterly deliverables.",
    expected: "It shouldn't take more than 15 minutes to review the quarterly deliverables.",
    baselinePassing: true,
  },
  {
    id: 'work-04',
    category: 'workplace-everyday',
    typed: "Let's schedule a brief retrospective to discuss tradeoffs and key takeaways.",
    expected: "Let's schedule a brief retrospective to discuss tradeoffs and key takeaways.",
    baselinePassing: true,
  },
  {
    id: 'work-05',
    category: 'workplace-everyday',
    typed: "That's a pragmatic mitigation plan; we can prioritize the remaining blockers tomorrow.",
    expected: "That's a pragmatic mitigation plan; we can prioritize the remaining blockers tomorrow.",
    baselinePassing: true,
  },
  {
    id: 'work-06',
    category: 'workplace-everyday',
    typed: "He doesn't think the committee will reach a unanimous decision without more data.",
    expected: "He doesn't think the committee will reach a unanimous decision without more data.",
    baselinePassing: true,
  },
  {
    id: 'work-07',
    category: 'workplace-everyday',
    typed: 'Can we accommodate both remote and hybrid coworkers for the afternoon workshop?',
    expected: 'Can we accommodate both remote and hybrid coworkers for the afternoon workshop?',
    baselinePassing: true,
  },
  {
    id: 'work-08',
    category: 'workplace-everyday',
    typed: 'The postmortem highlighted several discrepancies in our incident triage playbook.',
    expected: 'The postmortem highlighted several discrepancies in our incident triage playbook.',
    baselinePassing: true,
  },
  {
    id: 'work-09',
    category: 'workplace-everyday',
    typed: "What's the feasibility of reducing bureaucracy while keeping audit logs traceable?",
    expected: "What's the feasibility of reducing bureaucracy while keeping audit logs traceable?",
    baselinePassing: true,
  },
  {
    id: 'work-10',
    category: 'workplace-everyday',
    typed: 'As an entrepreneur, she cares deeply about usability, accessibility, and ergonomics.',
    expected: 'As an entrepreneur, she cares deeply about usability, accessibility, and ergonomics.',
    baselinePassing: true,
  },
  {
    id: 'work-11',
    category: 'workplace-everyday',
    typed: "We wouldn't ignore intermittent fluctuations in infrastructure uptime or latency.",
    expected: "We wouldn't ignore intermittent fluctuations in infrastructure uptime or latency.",
    baselinePassing: true,
  },
  {
    id: 'work-12',
    category: 'workplace-everyday',
    typed: 'Please double-check the terminology in section 3 (pages 12-18) before publishing.',
    expected: 'Please double-check the terminology in section 3 (pages 12-18) before publishing.',
    baselinePassing: true,
  },

  // === H. Rare & Specialized Valid English Word Protection (8) ===
  {
    id: 'rare-01',
    category: 'rare-word-protection',
    typed: 'Each ephemeral container mounts a canonical read-only volume.',
    expected: 'Each ephemeral container mounts a canonical read-only volume.',
    baselinePassing: true,
  },
  {
    id: 'rare-02',
    category: 'rare-word-protection',
    typed: 'Keep the schema separate from the color scheme on every line.',
    expected: 'Keep the schema separate from the color scheme on every line.',
    baselinePassing: true,
  },
  {
    id: 'rare-03',
    category: 'rare-word-protection',
    typed: 'After recuperating from the outage, the team tightened security and kept striving.',
    expected: 'After recuperating from the outage, the team tightened security and kept striving.',
    baselinePassing: true,
  },
  {
    id: 'rare-04',
    category: 'rare-word-protection',
    typed: 'These two modules are orthogonal, so decoupling them is straightforward.',
    expected: 'These two modules are orthogonal, so decoupling them is straightforward.',
    baselinePassing: true,
  },
  {
    id: 'rare-05',
    category: 'rare-word-protection',
    typed: 'Provenance tracking guarantees reproducible reconciliation across heterogeneous nodes.',
    expected: 'Provenance tracking guarantees reproducible reconciliation across heterogeneous nodes.',
    baselinePassing: true,
  },
  {
    id: 'rare-06',
    category: 'rare-word-protection',
    typed: 'Ubiquitous mobile devices changed how people write succinctly every day.',
    expected: 'Ubiquitous mobile devices changed how people write succinctly every day.',
    baselinePassing: true,
  },
  {
    id: 'rare-07',
    category: 'rare-word-protection',
    typed: 'The scaffolding propagates invariants transitively through every subpackage.',
    expected: 'The scaffolding propagates invariants transitively through every subpackage.',
    baselinePassing: true,
  },
  {
    id: 'rare-08',
    category: 'rare-word-protection',
    typed: 'Empirical ablation studies substantiate our claims without idiosyncratic caveats.',
    expected: 'Empirical ablation studies substantiate our claims without idiosyncratic caveats.',
    baselinePassing: true,
  },

  // === I. Extended Realistic English Typos (10) ===
  {
    id: 'etypo-01',
    category: 'extended-typos',
    typed: 'we will definately seperate these two files',
    expected: 'we will definitely separate these two files',
    baselinePassing: true,
  },
  {
    id: 'etypo-02',
    category: 'extended-typos',
    typed: 'wait untill this wierd error disappears',
    expected: 'wait until this weird error disappears',
    baselinePassing: true,
  },
  {
    id: 'etypo-03',
    category: 'extended-typos',
    typed: 'a sudden crash occured in the enviroment',
    expected: 'a sudden crash occurred in the environment',
    baselinePassing: true,
  },
  {
    id: 'etypo-04',
    category: 'extended-typos',
    typed: 'this room can accomodate all guests',
    expected: 'this room can accommodate all guests',
    baselinePassing: true,
  },
  {
    id: 'etypo-05',
    category: 'extended-typos',
    typed: 'it is necesary to make it availble today',
    expected: 'it is necessary to make it available today',
    baselinePassing: true,
  },
  {
    id: 'etypo-06',
    category: 'extended-typos',
    typed: 'our asyncronous worker is determnistic',
    expected: 'our asynchronous worker is deterministic',
    baselinePassing: true,
  },
  {
    id: 'etypo-07',
    category: 'extended-typos',
    typed: 'my freind is comming to the office soon',
    expected: 'my friend is coming to the office soon',
    baselinePassing: true,
  },
  {
    id: 'etypo-08',
    category: 'extended-typos',
    typed: 'an independnt audit of goverment records',
    expected: 'an independent audit of government records',
    baselinePassing: true,
  },
  {
    id: 'etypo-09',
    category: 'extended-typos',
    typed: 'great user experiance with zero friction',
    expected: 'great user experience with zero friction',
    baselinePassing: true,
  },
  {
    id: 'etypo-10',
    category: 'extended-typos',
    typed: 'check the databse scheam and endponit',
    expected: 'check the database schema and endpoint',
    baselinePassing: true,
  },

  // === J. Space-Signaled Xiaohe-Colliding English Phrases (10) ===
  {
    id: 'space-01',
    category: 'space-signal',
    typed: 'name code',
    expected: 'name code',
    baselinePassing: true,
  },
  {
    id: 'space-02',
    category: 'space-signal',
    typed: 'mode line',
    expected: 'mode line',
    baselinePassing: true,
  },
  {
    id: 'space-03',
    category: 'space-signal',
    typed: 'path name',
    expected: 'path name',
    baselinePassing: true,
  },
  {
    id: 'space-04',
    category: 'space-signal',
    typed: 'data lake',
    expected: 'data lake',
    baselinePassing: true,
  },
  {
    id: 'space-05',
    category: 'space-signal',
    typed: 'go live',
    expected: 'go live',
    baselinePassing: true,
  },
  {
    id: 'space-06',
    category: 'space-signal',
    typed: 'so so',
    expected: 'so so',
    baselinePassing: true,
  },
  {
    id: 'space-07',
    category: 'space-signal',
    typed: 'he made me go home',
    expected: 'he made me go home',
    baselinePassing: true,
  },
  {
    id: 'space-08',
    category: 'space-signal',
    typed: 'she gave me some lime',
    expected: 'she gave me some lime',
    baselinePassing: true,
  },
  {
    id: 'space-09',
    category: 'space-signal',
    typed: 'he likes to bake cake at home',
    expected: 'he likes to bake cake at home',
    baselinePassing: true,
  },
  {
    id: 'space-10',
    category: 'space-signal',
    typed: 'we need to move the base case to the top',
    expected: 'we need to move the base case to the top',
    baselinePassing: true,
  },

  // === K. Mixed Chinese + English with Typos ===
  {
    id: 'mixed-01',
    category: 'mixed-with-typos',
    typed: 'womf ys raect he typescrpit xpddma',
    expected: '我们用 React 和 TypeScript 写代码',
    baselinePassing: true,
    note: '"he" sandwiched between two EN words (React ... TypeScript) gets double EN transition bonus -> stays "he" instead of 和',
  },
  {
    id: 'mixed-02',
    category: 'mixed-with-typos',
    typed: 'vege funciton yz yige bug',
    expected: '这个 function 有一个 bug',
    baselinePassing: true,
    note: '"bu" decoded as 不 (zh) -> trailing "g" trapped in ghostKey ("有一个不" + ghost "g")',
  },
  {
    id: 'mixed-03',
    category: 'mixed-with-typos',
    typed: 'ba user de name gd yixx',
    expected: '把 user 的 name 改一下',
    baselinePassing: true,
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
  {
    id: 'bs-05',
    keys: [
      ...'asynchronous ',
      ...'midle',
      '{Backspace}',
      '{Backspace}',
      ...'dleware',
    ],
    expected: 'asynchronous middleware',
  },
  {
    id: 'bs-06',
    keys: [
      ...'update the schem',
      '{Backspace}',
      ...'ma file',
    ],
    expected: 'update the schema file',
  },
  {
    id: 'bs-07',
    keys: [
      ..."don't forgte",
      '{Backspace}',
      '{Backspace}',
      ...'et to save.',
    ],
    expected: "don't forget to save.",
  },
  {
    id: 'bs-08',
    keys: [
      ...'deterministic ',
      ...'benchmrk',
      '{Backspace}',
      '{Backspace}',
      ...'ark results',
    ],
    expected: 'deterministic benchmark results',
  },
];

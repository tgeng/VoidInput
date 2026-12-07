import type { LexiconData } from '../shared/types';

function isValidLexiconData(data: unknown): data is LexiconData {
  if (!data || typeof data !== 'object') return false;
  const candidate = data as Record<string, unknown>;
  return (
    candidate.chars !== null &&
    typeof candidate.chars === 'object' &&
    candidate.phrases !== null &&
    typeof candidate.phrases === 'object' &&
    candidate.english !== null &&
    typeof candidate.english === 'object'
  );
}

/**
 * Tiny synchronous fallback lexicon used if fetching the compiled JSON fails.
 */
export function createFallbackLexicon(): LexiconData {
  return {
    chars: {
      wo: [['我', 14.9], ['握', 9.2]],
      ni: [['你', 14.6], ['拟', 9.0]],
      ta: [['他', 14.2], ['她', 13.8], ['它', 12.6]],
      de: [['的', 15.2], ['得', 13.4], ['地', 13.2]],
      ui: [['是', 14.5], ['时', 12.9], ['事', 12.7], ['使', 12.2]],
      bu: [['不', 14.4], ['部', 12.3]],
      zd: [['在', 14.3], ['再', 12.4]],
      yg: [['用', 13.5], ['永', 11.2]],
      le: [['了', 14.3], ['乐', 10.6]],
      hc: [['好', 13.6], ['号', 11.8]],
      yi: [['一', 14.2], ['以', 13.0], ['已', 11.9]],
      xp: [['写', 12.2], ['些', 12.6], ['谢', 11.8]],
      dd: [['代', 11.9], ['带', 12.1], ['大', 13.4]],
      ma: [['吗', 13.1], ['码', 11.2], ['马', 11.4]],
      he: [['和', 13.8], ['合', 12.0], ['何', 11.5]],
      go: [['过', 13.1], ['国', 12.9], ['果', 12.2]],
      ai: [['爱', 12.6], ['矮', 9.6]],
      qu: [['去', 13.2], ['取', 11.8]],
      ld: [['来', 13.5]],
      ve: [['这', 14.1], ['着', 13.6]],
      na: [['那', 13.4], ['哪', 12.5]],
      me: [['么', 13.5]],
      mf: [['们', 13.7]],
      do: [['多', 13.1]],
      dz: [['都', 13.4]],
      yz: [['有', 14.0], ['又', 12.5]],
      mw: [['没', 13.4], ['每', 11.8]],
      ke: [['可', 13.2], ['科', 11.5]],
      hf: [['很', 13.0]],
      di: [['低', 11.2], ['第', 12.5], ['地', 12.1]],
      no: [['诺', 9.8]],
      so: [['所', 12.9], ['锁', 10.2]],
      to: [['拖', 10.3], ['托', 10.6]],
    },
    phrases: {
      nihc: [['你好', 8.3]],
      womf: [['我们', 13.6]],
      nimf: [['你们', 12.4]],
      tamf: [['他们', 13.1]],
      xihr: [['喜欢', 11.6]],
      ddma: [['代码', 10.2]],
      uijp: [['世界', 10.7]],
      keyi: [['可以', 12.2]],
      yijk: [['已经', 11.8]],
      wwufme: [['为什么', 11.5]],
      uiyg: [['使用', 11.2]],
      jmtr: [['今天', 11.7]],
      mwyz: [['没有', 13.2]],
      buui: [['不是', 12.4]],
      name: [['那么', 12.1], ['那没', 6.5]],
      like: [['立刻', 9.5], ['理科', 7.2]],
      code: [['错的', 6.8]],
    },
    english: {
      the: ['the', 14.9],
      you: ['you', 15.2],
      to: ['to', 14.6],
      it: ['it', 14.4],
      in: ['in', 13.8],
      is: ['is', 13.7],
      we: ['we', 13.7],
      he: ['he', 13.6],
      me: ['me', 13.7],
      on: ['on', 13.5],
      do: ['do', 13.3],
      no: ['no', 13.3],
      so: ['so', 13.0],
      go: ['go', 12.9],
      if: ['if', 12.8],
      at: ['at', 12.7],
      like: ['like', 12.8],
      name: ['name', 11.1],
      code: ['code', 10.5],
      data: ['data', 10.4],
      node: ['node', 10.0],
      page: ['page', 10.2],
      path: ['path', 10.0],
      time: ['time', 12.6],
      hello: ['hello', 11.0],
      world: ['world', 11.2],
      react: ['React', 10.6],
      typescript: ['TypeScript', 10.6],
      javascript: ['JavaScript', 10.6],
      prosemirror: ['ProseMirror', 10.2],
      chrome: ['Chrome', 10.8],
      github: ['GitHub', 10.8],
      webgpu: ['WebGPU', 10.2],
      llm: ['LLM', 10.6],
      api: ['API', 11.2],
      pwa: ['PWA', 10.0],
      ollama: ['Ollama', 10.2],
      dom: ['DOM', 10.4],
      docker: ['Docker', 10.6],
      python: ['Python', 10.6],
      rust: ['Rust', 10.4],
      linux: ['Linux', 10.6],
      tailwind: ['Tailwind', 10.2],
      vscode: ['VSCode', 10.4],
      nextjs: ['Next.js', 10.4],
      latency: ['latency', 10.2],
      ui: ['UI', 9.0],
      ai: ['AI', 9.0],
    },
  };
}

/**
 * Loads the compiled LexiconData JSON from an extension or HTTP URL,
 * falling back cleanly to a minimal synchronous lexicon if fetch fails.
 */
export async function loadLexiconFromUrl(url: string): Promise<LexiconData> {
  try {
    const response = await fetch(url);
    if (!response.ok) {
      console.warn(`[VoidInput] Failed to fetch lexicon (${response.status}), using fallback.`);
      return createFallbackLexicon();
    }
    const data: unknown = await response.json();
    if (!isValidLexiconData(data)) {
      console.warn('[VoidInput] Invalid lexicon payload shape, using fallback.');
      return createFallbackLexicon();
    }
    return data;
  } catch (err) {
    console.warn('[VoidInput] Error loading lexicon, using fallback:', err);
    return createFallbackLexicon();
  }
}

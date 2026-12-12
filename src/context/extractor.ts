import { pinyin } from 'pinyin-pro';
import { getQuanpinIndex } from '../core/quanpin';
import { getShuangpinAdapter } from '../core/shuangpin';
import { pinyinListToXiaohe } from '../core/xiaohe';
import { isBilingualHomographRaw } from '../shared/constants';
import type { DomainKind, HotwordBundle, InputSchemeId } from '../shared/types';

const MAX_PAGE_SUMMARY_LEN = 220;
const MAX_ZH_TERMS = 80;
const MAX_EN_TERMS = 120;
const MAX_TEXT_BUDGET = 5000;
const MAX_HEADINGS = 12;
const MAX_CODE_NODES = 30;
const MAX_NEARBY_SIBLINGS = 12;
const MAX_FALLBACK_NODES = 250;
const XIAOHE_CACHE_LIMIT = 2000;

/** Common polyphonic tech/domain words where default single-char pinyin can be inaccurate. */
const POLYPHONIC_TERM_OVERRIDES: Record<string, string[]> = {
  重构: ['chong', 'gou'],
  重写: ['chong', 'xie'],
  重命名: ['chong', 'ming', 'ming'],
  重定向: ['chong', 'ding', 'xiang'],
  重载: ['chong', 'zai'],
  回调: ['hui', 'diao'],
  回调函数: ['hui', 'diao', 'han', 'shu'],
  调度: ['diao', 'du'],
  行号: ['hang', 'hao'],
  换行: ['huan', 'hang'],
  首行: ['shou', 'hang'],
  末行: ['mo', 'hang'],
  下载: ['xia', 'zai'],
  加载: ['jia', 'zai'],
  长连接: ['chang', 'lian', 'jie'],
  校验: ['jiao', 'yan'],
  字节: ['zi', 'jie'],
  缓存: ['huan', 'cun'],
};

/** High-frequency Chinese glue/function/prose characters used to segment continuous runs into candidate terms. */
const ZH_BOUNDARY_CHARS = new Set(
  '的了着过是在有和与及或并而但却也都就才又还把被让给对向从到为以因由于我你他她它们这那哪谁么吗呢吧啊呀哦哇啦很更最太真不没无非未将已正请要会能可该想需得地之嘛呗嗯哈诶一二三四五六七八九十两百千万零几每各某此其另令个条段句次遍位件份去来做打写看听问找用拿放叫像比等走跑点按删改选跳外资案屏'
);

/** Common Chinese function/filler/generic UI prose terms that should not be boosted as hotwords. */
const ZH_STOP_TERMS = new Set([
  '我们', '你们', '他们', '她们', '它们', '自己', '大家', '别人',
  '这个', '那个', '这些', '那些', '这里', '那里', '哪里', '这样', '那样',
  '什么', '怎么', '怎样', '为什么', '哪个', '多少', '几时',
  '可以', '能够', '应该', '需要', '必须', '想要', '准备', '开始',
  '已经', '正在', '将要', '曾经', '还是', '或者', '并且', '而且',
  '因为', '所以', '如果', '但是', '虽然', '不过', '然而', '因此',
  '关于', '对于', '由于', '以及', '通过', '进行', '使用', '处理',
  '没有', '不是', '就是', '都是', '也是', '还有', '只有', '只要',
  '一下', '一些', '一点', '一种', '一个', '一般', '一直', '一起',
  '然后', '接着', '其实', '确实', '可能', '大概', '非常', '比较',
  '另外', '第一', '第二', '第三', '候选', '上屏', '跳屏', '删除',
  '取消', '确定', '确认', '保存', '提交', '刷新', '返回', '继续',
  '完成', '关闭', '打开', '输入', '输出', '选择', '修改', '更新',
  '添加', '查看', '检查', '测试', '问题', '方法', '情况', '结果',
  '原因', '意思', '地方', '东西', '时候', '现在', '今天', '昨天',
  '明天', '刚才', '刚刚', '之前', '之后', '下面', '上面', '里面',
  '外面', '这么', '那么', '你好', '谢谢', '再见', '哈哈',
]);

/** Common English words / language keywords excluded from `enMap` unless internal camelCase or custom. */
const EN_COMMON_STOPWORDS = new Set([
  'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'any', 'can',
  'had', 'her', 'was', 'one', 'our', 'out', 'day', 'get', 'has', 'him',
  'his', 'how', 'man', 'new', 'now', 'old', 'see', 'two', 'way', 'who',
  'did', 'its', 'let', 'put', 'say', 'she', 'too', 'use', 'that', 'with',
  'have', 'this', 'will', 'your', 'from', 'they', 'know', 'want', 'been',
  'good', 'much', 'some', 'time', 'very', 'when', 'come', 'here', 'just',
  'like', 'long', 'make', 'many', 'more', 'only', 'over', 'such', 'take',
  'than', 'them', 'well', 'were', 'what', 'also', 'back', 'even', 'give',
  'most', 'then', 'there', 'these', 'think', 'those', 'where', 'which',
  'while', 'would', 'about', 'after', 'could', 'first', 'other', 'their',
  'using', 'please', 'hello', 'welcome', 'thanks', 'thank', 'note', 'info',
  'warning', 'error', 'update', 'create', 'delete', 'check', 'files', 'file',
  'fix', 'add', 'edit', 'save', 'open', 'close', 'send', 'read', 'view',
  'list', 'item', 'items', 'home', 'user', 'users', 'work', 'best', 'free',
  'real', 'fast', 'easy', 'next', 'last', 'main', 'full', 'high', 'part',
  'step', 'form', 'link', 'post', 'sign', 'log', 'click', 'submit', 'cancel',
  'name', 'code', 'data', 'side', 'done', 'line', 'made', 'mode', 'node',
  'page', 'path', 'role', 'rule', 'sale', 'go', 'do', 'he', 'me', 'no',
  'so', 'to', 'in', 'on', 'at', 'by', 'as', 'is', 'it', 'of', 'or', 'if',
  'const', 'let', 'var', 'function', 'return', 'import', 'export', 'default',
  'class', 'extends', 'implements', 'interface', 'type', 'enum', 'public',
  'private', 'protected', 'static', 'readonly', 'async', 'await', 'true',
  'false', 'null', 'undefined', 'void', 'never', 'string', 'number', 'boolean',
  'object', 'array', 'switch', 'case', 'break', 'continue', 'throw', 'catch',
  'finally', 'else', 'elif', 'endif', 'into',
  'am', 'pm', 'an', 'be', 'my', 'up', 'us', 'we', 'ok', 'hi', 'oh', 'ah', 'id', 're', 'cc',
  'pst', 'pdt', 'est', 'edt', 'utc', 'gmt',
  'mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun',
  'jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec',
]);

const xiaoheMemo = new Map<string, string | null>();

/** Convert a 2..8-char Chinese term to its Xiaohe Shuangpin key sequence. */
export function chineseTermToXiaohe(term: string): string | null {
  const clean = term.trim();
  if (!/^[\u4e00-\u9fff]{2,8}$/.test(clean)) return null;

  const cached = xiaoheMemo.get(clean);
  if (cached !== undefined) return cached;

  let result: string | null = null;
  const override = POLYPHONIC_TERM_OVERRIDES[clean];
  if (override) {
    result = pinyinListToXiaohe(override);
  } else {
    const syllables = pinyin(clean, { toneType: 'none', type: 'array', v: true });
    if (syllables.length === clean.length) {
      result = pinyinListToXiaohe(syllables);
    }
  }

  if (xiaoheMemo.size >= XIAOHE_CACHE_LIMIT) {
    xiaoheMemo.clear();
  }
  xiaoheMemo.set(clean, result);
  return result;
}

/** Detect the high-level `DomainKind` from a URL or hostname string. */
export function detectDomainKind(urlOrHost: string): DomainKind {
  if (!urlOrHost) return 'generic';

  let host = urlOrHost.trim().toLowerCase();
  let pathname = '';
  try {
    if (host.includes('://')) {
      const parsed = new URL(host);
      host = parsed.hostname.toLowerCase();
      pathname = parsed.pathname.toLowerCase();
    } else {
      const slashIdx = host.indexOf('/');
      if (slashIdx >= 0) {
        pathname = host.slice(slashIdx);
        host = host.slice(0, slashIdx);
      }
      host = host.split(':')[0];
    }
  } catch {
    host = host.split('/')[0].split(':')[0];
  }

  if (!host) return 'generic';

  if (/(^|\.)github\.(com|dev|io)$/.test(host) || host === 'githubusercontent.com' || host.endsWith('.githubusercontent.com')) {
    return 'github';
  }
  if (/(^|\.)slack\.com$/.test(host)) {
    return 'slack';
  }
  if (host === 'mail.google.com' || /(^|\.)gmail\.com$/.test(host)) {
    return 'gmail';
  }
  if (/(^|\.)notion\.(so|site)$/.test(host)) {
    return 'notion';
  }
  if (
    host === 'docs.google.com' ||
    /(^|\.)readthedocs\.(io|org)$/.test(host) ||
    /(^|\.)gitbook\.io$/.test(host) ||
    host === 'devdocs.io' ||
    host === 'developer.mozilla.org' ||
    /^docs\./.test(host) ||
    /^developer\./.test(host) ||
    pathname.startsWith('/docs/')
  ) {
    return 'docs';
  }
  if (
    /(^|\.)(gitlab\.com|bitbucket\.org|stackoverflow\.com|stackexchange\.com|codepen\.io|codesandbox\.io|stackblitz\.com|replit\.com|vscode\.dev|npmjs\.com|pypi\.org|crates\.io|juejin\.cn|segmentfault\.com)$/.test(
      host
    ) ||
    /(^|\.)leetcode\.(com|cn)$/.test(host) ||
    /^code\./.test(host)
  ) {
    return 'code';
  }

  return 'generic';
}

function isSensitiveInput(el: Element): boolean {
  if (el.tagName !== 'INPUT') return false;
  const input = el as HTMLInputElement;
  const type = (input.type || input.getAttribute('type') || '').toLowerCase();
  if (type === 'password' || type === 'hidden') return true;
  const autoComplete = (el.getAttribute('autocomplete') || '').toLowerCase();
  return autoComplete.includes('password') || autoComplete.startsWith('cc-');
}

function isHiddenOrSkippedElement(el: Element): boolean {
  const tag = el.tagName;
  if (
    tag === 'SCRIPT' ||
    tag === 'STYLE' ||
    tag === 'NOSCRIPT' ||
    tag === 'TEMPLATE' ||
    tag === 'SVG' ||
    tag === 'CANVAS'
  ) {
    return true;
  }
  if (isSensitiveInput(el)) return true;
  if (el.hasAttribute('hidden') || (el as HTMLElement).hidden === true) return true;
  if (el.getAttribute('aria-hidden') === 'true') return true;

  const styleAttr = el.getAttribute('style');
  if (styleAttr) {
    const compact = styleAttr.replace(/\s+/g, '').toLowerCase();
    if (compact.includes('display:none') || compact.includes('visibility:hidden')) {
      return true;
    }
  }
  return false;
}

function hasHiddenAncestor(el: Element | null): boolean {
  let cur: Element | null = el;
  while (cur) {
    if (isHiddenOrSkippedElement(cur)) return true;
    cur = cur.parentElement;
  }
  return false;
}

/** Collect visible text inside an element, strictly skipping password inputs, scripts, styles, and hidden nodes. */
function collectVisibleText(
  root: Element,
  maxChars: number,
  excludeEl?: Element | null
): string {
  if (isHiddenOrSkippedElement(root) || (excludeEl && root === excludeEl)) return '';

  const parts: string[] = [];
  let length = 0;
  let visited = 0;

  const doc = root.ownerDocument;
  const NodeCtor = doc.defaultView?.Node;
  const TEXT_NODE = NodeCtor?.TEXT_NODE ?? 3;
  const ELEMENT_NODE = NodeCtor?.ELEMENT_NODE ?? 1;

  const stack: Node[] = [root];
  while (stack.length > 0 && length < maxChars && visited < MAX_FALLBACK_NODES) {
    const node = stack.pop()!;
    visited++;

    if (node.nodeType === TEXT_NODE) {
      const text = node.textContent?.replace(/\s+/g, ' ').trim();
      if (text) {
        parts.push(text);
        length += text.length + 1;
      }
      continue;
    }

    if (node.nodeType === ELEMENT_NODE) {
      const el = node as Element;
      if (isHiddenOrSkippedElement(el) || (excludeEl && el === excludeEl) || el.tagName === 'TEXTAREA') {
        continue;
      }
      // Push children in reverse so DFS visits them in document order.
      const children = el.childNodes;
      for (let i = children.length - 1; i >= 0; i--) {
        stack.push(children[i]);
      }
    }
  }

  return parts.join(' ').slice(0, maxChars).trim();
}

/**
 * Collect the MOST RECENT (tail) visible text inside an element via reverse-order DFS
 * (bottom-to-top, right-to-left), returning chunks in natural reading order.
 * Ideal for chat message lists / long document sections right above the input composer.
 */
function collectTailVisibleText(
  root: Element,
  maxChars: number,
  excludeEl?: Element | null
): string {
  if (isHiddenOrSkippedElement(root) || (excludeEl && root === excludeEl)) return '';

  const partsRev: string[] = [];
  let length = 0;
  let visited = 0;

  const doc = root.ownerDocument;
  const NodeCtor = doc.defaultView?.Node;
  const TEXT_NODE = NodeCtor?.TEXT_NODE ?? 3;
  const ELEMENT_NODE = NodeCtor?.ELEMENT_NODE ?? 1;

  const stack: Node[] = [root];
  while (stack.length > 0 && length < maxChars && visited < MAX_FALLBACK_NODES) {
    const node = stack.pop()!;
    visited++;

    if (node.nodeType === TEXT_NODE) {
      const text = node.textContent?.replace(/\s+/g, ' ').trim();
      if (text) {
        partsRev.push(text);
        length += text.length + 1;
      }
      continue;
    }

    if (node.nodeType === ELEMENT_NODE) {
      const el = node as Element;
      if (
        isHiddenOrSkippedElement(el) ||
        (excludeEl && el === excludeEl) ||
        el.tagName === 'TEXTAREA' ||
        el.getAttribute('contenteditable') === 'true'
      ) {
        continue;
      }
      // Push children in forward order so stack.pop() visits LAST children (newest messages) first!
      const children = el.childNodes;
      for (let i = 0; i < children.length; i++) {
        stack.push(children[i]);
      }
    }
  }

  partsRev.reverse();
  const joined = partsRev.join(' ').trim();
  return joined.length > maxChars ? joined.slice(-maxChars).trimStart() : joined;
}

function normalizeWhitespace(text: string): string {
  return text.replace(/\s+/g, ' ').trim();
}

function collectNearbyText(activeEl: Element | null, maxChars: number): string {
  if (!activeEl || isSensitiveInput(activeEl)) return '';

  const prevChunksRev: string[] = [];
  const nextChunks: string[] = [];
  let total = 0;

  // Include non-sensitive aria-label/placeholder hints (e.g. "Reply to Alice").
  const label = activeEl.getAttribute('aria-label') || activeEl.getAttribute('placeholder');
  const labelChunk = label && normalizeWhitespace(label).length <= 120 ? normalizeWhitespace(label) : '';

  let current: Element | null = activeEl;
  // Walk up to 28 ancestor levels (real SPAs like Duck.ai need depth 9; ChatGPT needs depth 21!)
  for (let depth = 0; depth < 28 && current && total < maxChars; depth++) {
    const parent: Element | null = current.parentElement;
    if (!parent || parent.tagName === 'HTML') break;
    if (parent.tagName !== 'BODY' && isHiddenOrSkippedElement(parent)) break;

    let siblingCount = 0;
    let prev = current.previousElementSibling;
    while (prev && siblingCount < MAX_NEARBY_SIBLINGS && total < maxChars) {
      if (!isHiddenOrSkippedElement(prev)) {
        const budget = Math.min(800, maxChars - total);
        const text = collectTailVisibleText(prev, budget, activeEl);
        if (text) {
          prevChunksRev.push(text);
          total += text.length + 1;
        }
      }
      prev = prev.previousElementSibling;
      siblingCount++;
    }

    let next = current.nextElementSibling;
    let nextCount = 0;
    while (next && nextCount < 3 && total < maxChars) {
      if (!isHiddenOrSkippedElement(next)) {
        const text = collectVisibleText(next, Math.min(160, maxChars - total), activeEl);
        if (text) {
          nextChunks.push(text);
          total += text.length + 1;
        }
      }
      next = next.nextElementSibling;
      nextCount++;
    }

    if (parent.tagName === 'BODY') break;
    current = parent;
  }

  // Fallback for portal-mounted composers (or footer composers outside <main>):
  // directly read the tail of <main>, [role="main"], or [role="log"] when sibling walk was sparse.
  if (total < 300 && activeEl.ownerDocument?.querySelector) {
    const landmark = activeEl.ownerDocument.querySelector(
      '[role="log"], main, [role="main"]'
    );
    if (landmark && !landmark.contains(activeEl) && !isHiddenOrSkippedElement(landmark)) {
      const text = collectTailVisibleText(landmark, Math.min(800, maxChars - total), activeEl);
      if (text) {
        prevChunksRev.push(text);
        total += text.length + 1;
      }
    }
  }

  // Reorder preceding chunks chronologically (older -> newest right before activeEl)
  prevChunksRev.reverse();
  const ordered = [
    ...(labelChunk ? [labelChunk] : []),
    ...prevChunksRev,
    ...nextChunks,
  ];
  const joined = normalizeWhitespace(ordered.join(' '));
  return joined.length > maxChars ? joined.slice(-maxChars).trimStart() : joined;
}

function shouldKeepEnglishToken(
  token: string,
  fromCodeOrMention: boolean,
  englishLexicon?: Record<string, unknown>,
  customEnMap?: Record<string, string>,
  pinyinScheme: InputSchemeId = 'xiaohe'
): boolean {
  if (token.length < 2 || token.length > 36) return false;
  if (/^[0-9]+$/.test(token)) return false;
  if (/^[0-9a-f]{7,}$/i.test(token)) return false;

  const hasUpper = /[A-Z]/.test(token);
  const hasLower = /[a-z]/.test(token);
  const lower = token.toLowerCase();

  // Acronyms (API, DOM, SLM, IME, JSON) — skip stopword ALL-CAPS like THE/AND/FOR/NOT/ERROR/UPDATE.
  // Bilingual-homograph 2-letter acronyms (UI, AI) are frequency/signal-gated by addEnglishCandidates.
  if (hasUpper && !hasLower) {
    if (EN_COMMON_STOPWORDS.has(lower)) return false;
    return token.length >= 2 && token.length <= 10;
  }

  const hasInternalUpper = /^[a-z].*[A-Z]|^[A-Z].*[a-z].*[A-Z]/.test(token);
  if (EN_COMMON_STOPWORDS.has(lower)) {
    // Allow e.g. CodeMirror or TypeScript, reject generic "Name", "Code", "Fix", "name"
    return hasInternalUpper;
  }

  // Mixed case (ProseMirror, useEffect, VoidInput, Vitest, iOS)
  if (hasUpper && hasLower) {
    return true;
  }

  // Never let scraped all-lowercase non-dictionary legal Shuangpin sequences (e.g. `antvge`, `dawj`)
  // enter English hotwords and hijack Chinese input.
  const isLegalChineseSeq =
    pinyinScheme === 'quanpin'
      ? getQuanpinIndex().canSegmentFull(lower)
      : getShuangpinAdapter(pinyinScheme).isCompleteSequence(lower);
  if (
    !hasUpper &&
    isLegalChineseSeq &&
    !customEnMap?.[lower] &&
    englishLexicon &&
    !Object.prototype.hasOwnProperty.call(englishLexicon, lower)
  ) {
    return false;
  }

  // Pure lowercase tokens are kept only if sourced from <code>/<pre> or @mentions.
  return fromCodeOrMention && token.length >= 3;
}

interface EnCandidateState {
  enMap: Record<string, string>;
  countRef: { count: number };
  tokenCounts: Map<string, number>;
  strongKeys: Set<string>;
  pendingHomographs: Map<string, string>;
}

function addEnglishCandidates(
  text: string,
  fromCodeOrMention: boolean,
  enMap: Record<string, string>,
  enCountRef: { count: number },
  englishLexicon?: Record<string, unknown>,
  customEnMap?: Record<string, string>,
  pinyinScheme: InputSchemeId = 'xiaohe',
  enState?: EnCandidateState,
  fromStrongAcronymSignal = fromCodeOrMention
): void {
  if (!text || enCountRef.count >= MAX_EN_TERMS) return;
  const matches = text.match(/[A-Za-z][A-Za-z0-9]{1,35}/g);
  if (!matches) return;

  for (const token of matches) {
    if (enCountRef.count >= MAX_EN_TERMS) break;
    if (!shouldKeepEnglishToken(token, fromCodeOrMention, englishLexicon, customEnMap, pinyinScheme)) continue;

    const lower = token.toLowerCase();
    const isShortUpperHomograph =
      token === token.toUpperCase() &&
      token.length <= 2 &&
      isBilingualHomographRaw(lower, pinyinScheme) &&
      !customEnMap?.[lower];
    if (isShortUpperHomograph && enState) {
      const nextCount = (enState.tokenCounts.get(lower) ?? 0) + 1;
      enState.tokenCounts.set(lower, nextCount);
      if (fromStrongAcronymSignal) {
        enState.strongKeys.add(lower);
      }
      if (!enState.strongKeys.has(lower) && nextCount < 2) {
        enState.pendingHomographs.set(lower, token);
        continue;
      }
      enState.pendingHomographs.delete(lower);
    }

    const existing = enMap[lower];
    if (!existing) {
      enMap[lower] = token;
      enCountRef.count++;
    } else if (existing === lower && token !== lower) {
      // Upgrade plain lowercase to canonical mixed/uppercase casing.
      enMap[lower] = token;
    } else if (existing === existing.toUpperCase() && /[A-Z]/.test(token) && /[a-z]/.test(token)) {
      // Prefer mixed-case (e.g. ProseMirror) over ALL_CAPS if seen.
      enMap[lower] = token;
    }
  }
}

interface ZhTermStats {
  score: number;
  count: number;
  fromStrongSignal: boolean;
}

function addChineseCandidateStats(
  term: string,
  statsMap: Map<string, ZhTermStats>,
  weight: number,
  fromStrongSignal: boolean,
  incrementCount = true
): void {
  if (term.length < 2 || term.length > 4) return;
  if (ZH_STOP_TERMS.has(term)) return;

  let nonBoundaryCount = 0;
  for (const ch of term) {
    if (!ZH_BOUNDARY_CHARS.has(ch)) nonBoundaryCount++;
  }
  if (nonBoundaryCount === 0) return;

  const existing = statsMap.get(term);
  if (existing) {
    existing.score += weight;
    if (incrementCount) existing.count += 1;
    if (fromStrongSignal) existing.fromStrongSignal = true;
  } else {
    statsMap.set(term, {
      score: weight,
      count: incrementCount ? 1 : 0,
      fromStrongSignal,
    });
  }
}

function extractChineseTermsFromText(
  text: string,
  weight: number,
  statsMap: Map<string, ZhTermStats>,
  fromStrongSignal = false
): void {
  if (!text) return;

  // @mentions are always strong proper-noun signals; bracketed/quoted tags only in strong zones (title/headings)
  // so quoted typos in chat prose (e.g. "「令外」", "“好得”") never become hotwords.
  const specialRegex = fromStrongSignal
    ? /(?:「([^」]{2,4})」|《([^》]{2,4})》|【([^】]{2,4})】|“([^”]{2,4})”|@([\u4e00-\u9fff]{2,4}))/g
    : /@([\u4e00-\u9fff]{2,4})/g;
  for (const m of text.matchAll(specialRegex)) {
    const term = fromStrongSignal ? m[1] || m[2] || m[3] || m[4] || m[5] : m[1];
    if (term && /^[\u4e00-\u9fff]{2,4}$/.test(term)) {
      addChineseCandidateStats(term, statsMap, weight + 3, true);
    }
  }

  // Continuous Chinese runs
  const runs = text.match(/[\u4e00-\u9fff]{2,}/g);
  if (!runs) return;

  for (const run of runs) {
    // Split continuous run around boundary glue characters
    let cur = '';
    const subChunks: string[] = [];
    for (const ch of run) {
      if (ZH_BOUNDARY_CHARS.has(ch)) {
        if (cur.length >= 2) subChunks.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    if (cur.length >= 2) subChunks.push(cur);

    for (const chunk of subChunks) {
      if (chunk.length >= 2 && chunk.length <= 4) {
        addChineseCandidateStats(chunk, statsMap, weight, fromStrongSignal);
        if (chunk.length === 4 && fromStrongSignal) {
          // Also index 2-char halves for 4-char compounds from high-signal zones (title/headings)
          addChineseCandidateStats(chunk.slice(0, 2), statsMap, weight - 0.5, true, false);
          addChineseCandidateStats(chunk.slice(2, 4), statsMap, weight - 0.5, true, false);
        }
      } else if (chunk.length > 4 && fromStrongSignal) {
        const capped = chunk.slice(0, 12);
        // Strip leading stop 2-char prefix if present
        const trimmed = ZH_STOP_TERMS.has(capped.slice(0, 2)) ? capped.slice(2) : capped;
        if (trimmed.length >= 2 && trimmed.length <= 4) {
          addChineseCandidateStats(trimmed, statsMap, weight, true);
        } else {
          for (let i = 0; i + 2 <= trimmed.length; i++) {
            addChineseCandidateStats(trimmed.slice(i, i + 2), statsMap, Math.max(1, weight - 1), true);
          }
          for (let i = 0; i + 3 <= trimmed.length; i++) {
            addChineseCandidateStats(trimmed.slice(i, i + 3), statsMap, Math.max(1, weight - 0.5), true);
          }
        }
      }
    }
  }
}

function buildPageSummary(
  domainKind: DomainKind,
  title: string,
  headings: string[],
  nearbyText: string,
  bodySample: string
): string {
  const segments: string[] = [];
  if (title) segments.push(title);

  for (const h of headings) {
    if (!h) continue;
    if (title && (h === title || title.includes(h))) continue;
    segments.push(h);
    if (segments.join(' | ').length >= MAX_PAGE_SUMMARY_LEN) break;
  }

  if (segments.join(' | ').length < 100 && nearbyText) {
    segments.push(nearbyText.slice(0, 120));
  } else if (segments.join(' | ').length < 60 && bodySample) {
    segments.push(bodySample.slice(0, 120));
  }

  const body = normalizeWhitespace(segments.join(' | '));
  const rawSummary = body ? `${domainKind}: ${body}` : domainKind;

  if (rawSummary.length <= MAX_PAGE_SUMMARY_LEN) {
    return rawSummary;
  }
  return `${rawSummary.slice(0, MAX_PAGE_SUMMARY_LEN - 3).trimEnd()}...`;
}

const MAX_EXTRACT_TIME_MS = 12.0;

/**
 * Layer 0 Webpage Context & Hotword Extractor.
 * Safely harvests visible contextual text within a bounded ~12ms time budget while
 * strictly skipping password inputs, scripts, styles, and hidden nodes.
 */
export function extractWebpageContext(
  doc: Document,
  activeEl: Element | null,
  customHotwords: string[] = [],
  englishLexicon?: Record<string, unknown>,
  pinyinScheme: InputSchemeId = 'xiaohe'
): HotwordBundle {
  const startTime = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const isOverBudget = (): boolean =>
    (typeof performance !== 'undefined' ? performance.now() : Date.now()) - startTime >=
    MAX_EXTRACT_TIME_MS;

  const urlStr = doc?.location?.href || doc?.URL || '';
  const domainKind = detectDomainKind(urlStr);

  const enMap: Record<string, string> = {};
  const customEnMap: Record<string, string> = {};
  const enCountRef = { count: 0 };
  const enState: EnCandidateState = {
    enMap,
    countRef: enCountRef,
    tokenCounts: new Map(),
    strongKeys: new Set(),
    pendingHomographs: new Map(),
  };
  const customZhScoreMap = new Map<string, number>();
  const scrapedZhStatsMap = new Map<string, ZhTermStats>();

  // 1. Explicit user-configured custom hotwords (highest priority, separated from scraped webpage terms)
  for (const rawWord of customHotwords) {
    const word = rawWord.trim();
    if (!word) continue;
    if (/^[\u4e00-\u9fff]{2,8}$/.test(word)) {
      customZhScoreMap.set(word, (customZhScoreMap.get(word) ?? 0) + 100);
    } else {
      for (const m of word.matchAll(/[\u4e00-\u9fff]{2,8}/g)) {
        customZhScoreMap.set(m[0], (customZhScoreMap.get(m[0]) ?? 0) + 50);
      }
      if (/[A-Za-z]/.test(word)) {
        const lower = word.toLowerCase();
        if (!customEnMap[lower]) {
          customEnMap[lower] = word;
        }
        if (!enMap[lower] && enCountRef.count < MAX_EN_TERMS) {
          enMap[lower] = word;
          enCountRef.count++;
        }
        addEnglishCandidates(word, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
      }
    }
  }

  // 2. Document title (high-signal zone)
  const title = normalizeWhitespace(doc?.title || '');
  if (title) {
    addEnglishCandidates(title, false, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
    extractChineseTermsFromText(title, 5, scrapedZhStatsMap, true);
  }

  // Prefer nearest main/dialog/article landmark (NEVER trap inside a tiny composer <form>!)
  const localRoot: ParentNode =
    activeEl?.closest?.('main, [role="main"], [role="dialog"], article') ??
    doc?.querySelector?.('main, [role="main"]') ??
    doc;

  // 3. Main headings (h1, h2, h3) — always read at least first 3 headings before applying time budget
  const headings: string[] = [];
  if (doc?.querySelectorAll) {
    const headingEls =
      localRoot !== doc
        ? localRoot.querySelectorAll('h1, h2, h3')
        : doc.querySelectorAll('h1, h2, h3');
    const finalHeadingEls =
      headingEls.length > 0 || localRoot === doc
        ? headingEls
        : doc.querySelectorAll('h1, h2, h3');
    let hCount = 0;
    let hChars = 0;
    for (
      let i = 0;
      i < finalHeadingEls.length && hCount < MAX_HEADINGS && hChars < 600;
      i++
    ) {
      if (i >= 3 && isOverBudget()) break;
      const el = finalHeadingEls[i];
      if (hasHiddenAncestor(el)) continue;
      const text = collectVisibleText(el, 160);
      if (!text) continue;
      headings.push(text);
      hCount++;
      hChars += text.length;
      addEnglishCandidates(text, false, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
      extractChineseTermsFromText(text, 4, scrapedZhStatsMap, true);
    }
  }

  // 4. Nearby siblings / recent chat messages around activeEl (require count >= 2 for prose Chinese & EN homograph acronyms)
  const nearbyText = collectNearbyText(activeEl, 1600);
  if (nearbyText) {
    addEnglishCandidates(nearbyText, false, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, false);
    extractChineseTermsFromText(nearbyText, 3, scrapedZhStatsMap, false);
  }

  // 5. <code> / <pre> identifiers (scoped to local container first; check budget after first 5 nodes)
  if (localRoot?.querySelectorAll) {
    const scopedCodeEls = localRoot.querySelectorAll('code, pre');
    const codeEls =
      scopedCodeEls.length > 0 || localRoot === doc
        ? scopedCodeEls
        : doc.querySelectorAll('code, pre');
    let cCount = 0;
    let cChars = 0;
    for (
      let i = 0;
      i < codeEls.length && cCount < MAX_CODE_NODES && cChars < 2400;
      i++
    ) {
      if (i >= 5 && isOverBudget()) break;
      const el = codeEls[i];
      if (hasHiddenAncestor(el)) continue;
      const text = collectVisibleText(el, 220);
      if (!text) continue;
      cCount++;
      cChars += text.length;
      addEnglishCandidates(text, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
      extractChineseTermsFromText(text, 2, scrapedZhStatsMap, false);
    }
  }

  // 6. @mentions in text / explicit mention selectors
  if (localRoot?.querySelectorAll) {
    const mentionEls = localRoot.querySelectorAll(
      '[data-hovercard-type="user"], .user-mention, [data-qa="member_name"]'
    );
    for (let i = 0; i < mentionEls.length && i < 20; i++) {
      if (i >= 5 && isOverBudget()) break;
      const el = mentionEls[i];
      if (hasHiddenAncestor(el)) continue;
      const text = collectVisibleText(el, 48).replace(/^@/, '');
      if (!text) continue;
      addEnglishCandidates(text, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
      if (/^[\u4e00-\u9fff]{2,4}$/.test(text)) {
        addChineseCandidateStats(text, scrapedZhStatsMap, 5, true);
      }
    }
  }

  // 7. Bounded visible body sample if context is sparse
  let bodySample = '';
  const gatheredLen = title.length + headings.join(' ').length + nearbyText.length;
  if (!isOverBudget() && gatheredLen < 400 && doc?.body) {
    bodySample = collectTailVisibleText(
      doc.body,
      Math.min(1800, MAX_TEXT_BUDGET - gatheredLen),
      activeEl
    );
    if (bodySample) {
      const novelBodySample = nearbyText ? bodySample.replace(nearbyText, ' ').trim() : bodySample;
      if (novelBodySample) {
        addEnglishCandidates(novelBodySample, false, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, false);
        extractChineseTermsFromText(novelBodySample, 2, scrapedZhStatsMap, false);
      }
    }
  }

  // Also scan @mentions from harvested strings
  const combinedForMentions = `${nearbyText} ${bodySample}`;
  const atMatches = combinedForMentions.matchAll(/@([A-Za-z][A-Za-z0-9_-]{1,31}|[\u4e00-\u9fff]{2,4})/g);
  for (const m of atMatches) {
    const handle = m[1];
    if (/^[\u4e00-\u9fff]{2,4}$/.test(handle)) {
      addChineseCandidateStats(handle, scrapedZhStatsMap, 5, true);
    } else {
      addEnglishCandidates(handle, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, enState, true);
    }
  }

  // Build explicit customZhMap and tightened scrapedZhMap (requiring repeated occurrence count >= 2 or strong signal)
  const customZhMap: Record<string, string[]> = {};
  const customTermSet = new Set<string>();
  for (const [term] of Array.from(customZhScoreMap.entries()).sort((a, b) => b[1] - a[1])) {
    customTermSet.add(term);
    const code = chineseTermToXiaohe(term);
    if (!code) continue;
    if (!customZhMap[code]) {
      customZhMap[code] = [term];
    } else if (!customZhMap[code].includes(term)) {
      customZhMap[code].push(term);
    }
  }

  const sortedScrapedZhTerms = Array.from(scrapedZhStatsMap.entries())
    .filter(([term, stats]) => !customTermSet.has(term) && (stats.fromStrongSignal || stats.count >= 2))
    .sort((a, b) => b[1].score - a[1].score)
    .slice(0, MAX_ZH_TERMS);

  const scrapedZhMap: Record<string, string[]> = {};
  for (const [term] of sortedScrapedZhTerms) {
    const code = chineseTermToXiaohe(term);
    if (!code) continue;
    if (!scrapedZhMap[code]) {
      scrapedZhMap[code] = [term];
    } else if (!scrapedZhMap[code].includes(term)) {
      scrapedZhMap[code].push(term);
    }
  }

  const zhMap: Record<string, string[]> = {};
  for (const [code, list] of Object.entries(customZhMap)) {
    zhMap[code] = [...list];
  }
  for (const [code, list] of Object.entries(scrapedZhMap)) {
    if (!zhMap[code]) {
      zhMap[code] = [...list];
    } else {
      for (const term of list) {
        if (!zhMap[code].includes(term)) {
          zhMap[code].push(term);
        }
      }
    }
  }

  const pageSummary = buildPageSummary(domainKind, title, headings, nearbyText, bodySample);

  // Recent surrounding conversation/document text (tail 480 chars) for OpenJev shared-KV context
  const rawRecent = normalizeWhitespace(nearbyText || bodySample);
  const recentContext =
    rawRecent.length > 480 ? rawRecent.slice(-480).trimStart() : rawRecent;

  // Compact top ~24 Chinese & English proper nouns / entities for Layer 2 LLM conditioning
  const topHotwords: string[] = [];
  const seenHw = new Set<string>();
  const pushHw = (term: string): void => {
    const clean = term.trim();
    if (!clean || clean.length < 2 || clean.length > 32) return;
    const key = clean.toLowerCase();
    if (seenHw.has(key)) return;
    seenHw.add(key);
    topHotwords.push(clean);
  };

  // Priority 1: explicit custom hotwords
  for (const rawWord of customHotwords) {
    pushHw(rawWord);
    if (topHotwords.length >= 24) break;
  }

  // Priority 2: highest-scored qualifying scraped Chinese proper nouns/terms (prefer 2..6 char non-substrings)
  const zhQuota = Math.min(12, 24 - topHotwords.length);
  let zhAdded = 0;
  for (const [term] of sortedScrapedZhTerms) {
    if (zhAdded >= zhQuota) break;
    if (term.length < 2 || term.length > 6) continue;
    // Skip short 2-char substring if a longer superstring already made topHotwords
    if (term.length === 2 && topHotwords.some((w) => w.length > 2 && w.includes(term))) {
      continue;
    }
    pushHw(term);
    zhAdded++;
  }

  // Preserve explicit user custom hotword casing over any scraped webpage tokens
  for (const [lower, word] of Object.entries(customEnMap)) {
    enMap[lower] = word;
  }

  // Priority 3: English proper nouns / CamelCase / acronyms (prefer those appearing in recentContext or title/headings)
  const enContextCorpus = `${title} ${headings.join(' ')} ${recentContext}`.toLowerCase();
  const enEntries = Object.values(enMap).sort((a, b) => {
    const aInRecent = enContextCorpus.includes(a.toLowerCase()) ? 1 : 0;
    const bInRecent = enContextCorpus.includes(b.toLowerCase()) ? 1 : 0;
    if (aInRecent !== bInRecent) return bInRecent - aInRecent;
    const aRich = /[A-Z]/.test(a) ? 1 : 0;
    const bRich = /[A-Z]/.test(b) ? 1 : 0;
    return bRich - aRich || b.length - a.length;
  });
  for (const enTerm of enEntries) {
    if (topHotwords.length >= 24) break;
    pushHw(enTerm);
  }

  return {
    zhMap,
    customZhMap,
    scrapedZhMap,
    enMap,
    customEnMap,
    pageSummary,
    recentContext,
    topHotwords,
    domainKind,
    extractedAt: Date.now(),
  };
}

/**
 * Merge plain text obtained asynchronously (e.g. Google Docs `/export?format=txt`,
 * accessibility DOM text, or active session history) into an existing `HotwordBundle`.
 * Preserves explicit user `customZhMap` / `customEnMap` priority while enriching
 * `scrapedZhMap`, `zhMap`, `enMap`, `topHotwords`, and `recentContext`.
 */
export function mergePlainTextIntoHotwords(
  base: HotwordBundle,
  plainText: string,
  customHotwords: string[] = [],
  englishLexicon?: Record<string, unknown>,
  pinyinScheme: InputSchemeId = 'xiaohe'
): HotwordBundle {
  const rawLines = plainText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  const firstLine = rawLines[0] ?? '';

  const cleanText = normalizeWhitespace(plainText);
  if (!cleanText) {
    return base;
  }

  const scrapedZhStatsMap = new Map<string, ZhTermStats>();
  const enMap: Record<string, string> = { ...base.enMap };
  const customEnMap: Record<string, string> = { ...base.customEnMap };
  const enCountRef = { count: Object.keys(enMap).length };
  const mergeEnState: EnCandidateState = {
    enMap,
    countRef: enCountRef,
    tokenCounts: new Map(),
    strongKeys: new Set(Object.keys(base.enMap)),
    pendingHomographs: new Map(),
  };

  if (firstLine && firstLine.length <= 120) {
    addEnglishCandidates(firstLine, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, mergeEnState, true);
    extractChineseTermsFromText(firstLine, 4, scrapedZhStatsMap, true);
  }

  // Scan the heading + tail window (most relevant to current writing) for domain terms.
  const clipped =
    cleanText.length > MAX_TEXT_BUDGET
      ? `${cleanText.slice(0, 600)} ${cleanText.slice(-(MAX_TEXT_BUDGET - 600))}`
      : cleanText;

  addEnglishCandidates(clipped, false, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, mergeEnState, false);
  extractChineseTermsFromText(clipped, 2, scrapedZhStatsMap, false);

  // Also capture explicit @mentions or CamelCase/UPPER acronyms as strong signals
  const atMatches = clipped.matchAll(/@([A-Za-z][A-Za-z0-9_-]{1,31}|[\u4e00-\u9fff]{2,4})/g);
  for (const m of atMatches) {
    const handle = m[1];
    if (/^[\u4e00-\u9fff]{2,4}$/.test(handle)) {
      addChineseCandidateStats(handle, scrapedZhStatsMap, 5, true);
    } else {
      addEnglishCandidates(handle, true, enMap, enCountRef, englishLexicon, customEnMap, pinyinScheme, mergeEnState, true);
    }
  }

  const baseCustomZh = base.customZhMap ?? {};
  const baseScrapedZh = base.scrapedZhMap ?? base.zhMap ?? {};
  const baseTopHotwords = base.topHotwords ?? [];

  const customTermSet = new Set<string>();
  for (const list of Object.values(baseCustomZh)) {
    for (const term of list) customTermSet.add(term);
  }

  const sortedNewZhTerms = Array.from(scrapedZhStatsMap.entries())
    .filter(
      ([term, stats]) => !customTermSet.has(term) && (stats.fromStrongSignal || stats.count >= 2)
    )
    .sort((a, b) => b[1].score - a[1].score)
    .slice(0, MAX_ZH_TERMS);

  const scrapedZhMap: Record<string, string[]> = {};
  for (const [code, list] of Object.entries(baseScrapedZh)) {
    scrapedZhMap[code] = [...list];
  }
  for (const [term] of sortedNewZhTerms) {
    const code = chineseTermToXiaohe(term);
    if (!code) continue;
    if (!scrapedZhMap[code]) {
      scrapedZhMap[code] = [term];
    } else if (!scrapedZhMap[code].includes(term)) {
      scrapedZhMap[code].push(term);
    }
  }

  const zhMap: Record<string, string[]> = {};
  for (const [code, list] of Object.entries(baseCustomZh)) {
    zhMap[code] = [...list];
  }
  for (const [code, list] of Object.entries(scrapedZhMap)) {
    if (!zhMap[code]) {
      zhMap[code] = [...list];
    } else {
      for (const term of list) {
        if (!zhMap[code].includes(term)) {
          zhMap[code].push(term);
        }
      }
    }
  }

  for (const [lower, word] of Object.entries(customEnMap)) {
    enMap[lower] = word;
  }

  const mergedRecentRaw = normalizeWhitespace(
    base.recentContext ? `${cleanText} ${base.recentContext}` : cleanText
  );
  const recentContext =
    mergedRecentRaw.length > 480
      ? mergedRecentRaw.slice(-480).trimStart()
      : mergedRecentRaw;

  const topHotwords: string[] = [];
  const seenHw = new Set<string>();
  const pushHw = (term: string): void => {
    const clean = term.trim();
    if (!clean || clean.length < 2 || clean.length > 32) return;
    const key = clean.toLowerCase();
    if (seenHw.has(key)) return;
    seenHw.add(key);
    topHotwords.push(clean);
  };

  for (const rawWord of customHotwords) {
    pushHw(rawWord);
    if (topHotwords.length >= 24) break;
  }
  for (const [term] of sortedNewZhTerms) {
    if (topHotwords.length >= 16) break;
    if (term.length < 2 || term.length > 6) continue;
    if (term.length === 2 && topHotwords.some((w) => w.length > 2 && w.includes(term))) {
      continue;
    }
    pushHw(term);
  }
  for (const existing of baseTopHotwords) {
    if (topHotwords.length >= 20) break;
    pushHw(existing);
  }

  const enCorpus = `${base.pageSummary} ${recentContext}`.toLowerCase();
  const enEntries = Object.values(enMap).sort((a, b) => {
    const aInRecent = enCorpus.includes(a.toLowerCase()) ? 1 : 0;
    const bInRecent = enCorpus.includes(b.toLowerCase()) ? 1 : 0;
    if (aInRecent !== bInRecent) return bInRecent - aInRecent;
    const aRich = /[A-Z]/.test(a) ? 1 : 0;
    const bRich = /[A-Z]/.test(b) ? 1 : 0;
    return bRich - aRich || b.length - a.length;
  });
  for (const enTerm of enEntries) {
    if (topHotwords.length >= 24) break;
    pushHw(enTerm);
  }

  return {
    ...base,
    zhMap,
    scrapedZhMap,
    enMap,
    customEnMap,
    recentContext,
    topHotwords,
    extractedAt: Date.now(),
  };
}


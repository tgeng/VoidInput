// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { rescoreHeuristically } from '../src/ai/heuristic-rescorer';
import { buildRescorePrompt, parseAndValidatePatches } from '../src/ai/prompt';
import {
  SemanticRescorer,
  checkBackendHealth,
  clearOllamaHealthCache,
  clearOpenJevHealthCache,
} from '../src/ai/rescorer';
import {
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  parseOpenJevResponse,
  parseOpenJevSpanResponse,
} from '../src/ai/openjev';
import { handleCommand, handleRuntimeMessage } from '../src/background/service-worker';
import {
  chineseTermToXiaohe,
  detectDomainKind,
  extractWebpageContext,
} from '../src/context/extractor';
import { DEFAULT_SETTINGS } from '../src/shared/constants';
import type { RescoreRequest, RescoreSegmentInput } from '../src/shared/types';

function makeDoc(html: string, url: string): Document {
  const doc = new DOMParser().parseFromString(html, 'text/html');
  Object.defineProperty(doc, 'URL', { value: url, configurable: true });
  return doc;
}

function makeRequest(
  segments: RescoreSegmentInput[],
  overrides: Partial<RescoreRequest> = {}
): RescoreRequest {
  return {
    requestId: 'req-1',
    pageSummary: '',
    domainKind: 'generic',
    leftContext: '',
    segments,
    settings: {
      aiBackend: 'auto',
      ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
      ollamaModel: DEFAULT_SETTINGS.ollamaModel,
    },
    ...overrides,
  };
}

describe('Layer 0: Webpage Context & Hotword Extractor', () => {
  it('detects DomainKind accurately from URLs and hostnames', () => {
    expect(detectDomainKind('https://github.com/tgeng/voidinput/pull/1')).toBe('github');
    expect(detectDomainKind('https://app.slack.com/client/T123/C456')).toBe('slack');
    expect(detectDomainKind('https://mail.google.com/mail/u/0/#inbox')).toBe('gmail');
    expect(detectDomainKind('https://www.notion.so/my-workspace/Note-123')).toBe('notion');
    expect(detectDomainKind('https://docs.google.com/document/d/abc/edit')).toBe('docs');
    expect(detectDomainKind('https://developer.mozilla.org/en-US/docs/Web/API')).toBe('docs');
    expect(detectDomainKind('https://stackoverflow.com/questions/12345')).toBe('code');
    expect(detectDomainKind('https://www.wikipedia.org/wiki/Main_Page')).toBe('generic');
  });

  it('converts Chinese hotwords to Xiaohe codes and preserves English identifier casing', () => {
    const doc = makeDoc(
      `<!DOCTYPE html>
      <html>
        <head><title>讨论张学良与忘筌输入法重构 - GitHub</title></head>
        <body>
          <h1>使用 ProseMirror 和 useEffect 处理光标偏移</h1>
          <div id="thread">
            <div class="msg">上一条消息提到了 @AliceDev 和「小鹤双拼」</div>
            <div class="msg"><code>SemanticRescorer.useEffect(ProseMirror, vitest)</code></div>
            <textarea id="editor" aria-label="Reply to AliceDev"></textarea>
          </div>
        </body>
      </html>`,
      'https://github.com/org/repo/issues/42'
    );

    const activeEl = doc.getElementById('editor');
    const bundle = extractWebpageContext(doc, activeEl, ['忘筌', 'VoidInput']);

    expect(bundle.domainKind).toBe('github');
    // Chinese -> Xiaohe codes
    expect(chineseTermToXiaohe('张学良')).toBe('vhxtll');
    expect(chineseTermToXiaohe('忘筌')).toBe('whqr');
    expect(chineseTermToXiaohe('重构')).toBe('isgz');
    expect(bundle.zhMap.vhxtll).toContain('张学良');
    expect(bundle.zhMap.whqr).toContain('忘筌');
    expect(bundle.zhMap.isgz).toContain('重构');

    // English canonical casing
    expect(bundle.enMap.prosemirror).toBe('ProseMirror');
    expect(bundle.enMap.useeffect).toBe('useEffect');
    expect(bundle.enMap.voidinput).toBe('VoidInput');
    expect(bundle.enMap.semanticrescorer).toBe('SemanticRescorer');
    expect(bundle.enMap.alicedev).toBe('AliceDev');

    // Summary length <= 220
    expect(bundle.pageSummary.length).toBeGreaterThan(0);
    expect(bundle.pageSummary.length).toBeLessThanOrEqual(220);
  });

  it('strictly excludes password inputs, script/style tags, and hidden DOM nodes', () => {
    const doc = makeDoc(
      `<!DOCTYPE html>
      <html>
        <head>
          <title>Login</title>
          <style>.SecretCssToken { color: red; }</style>
        </head>
        <body>
          <h1>Account Portal</h1>
          <script>const SecretScriptVar = "秘密脚本词";</script>
          <div hidden>HiddenSecretTerm 秘密隐藏词</div>
          <div aria-hidden="true">AriaSecretWord 隐藏词二</div>
          <div style="display: none">DisplayNoneSecret</div>
          <form>
            <input type="password" id="pwd" value="SuperSecretPass123" placeholder="PasswordSecretHint" aria-label="TopSecretAria" />
            <input type="text" id="cc" autocomplete="current-password" value="SecretAutoPwd" placeholder="AutoPwdPlaceholder" />
            <input type="hidden" value="HiddenFieldSecret" />
            <input type="text" id="username" placeholder="PublicUserHint" />
          </form>
        </body>
      </html>`,
      'https://example.com/login'
    );

    const pwdEl = doc.getElementById('pwd');
    const bundle = extractWebpageContext(doc, pwdEl);

    const serialized = JSON.stringify(bundle);
    expect(serialized).not.toContain('SuperSecretPass123');
    expect(serialized).not.toContain('PasswordSecretHint');
    expect(serialized).not.toContain('TopSecretAria');
    expect(serialized).not.toContain('SecretAutoPwd');
    expect(serialized).not.toContain('AutoPwdPlaceholder');
    expect(serialized).not.toContain('SecretScriptVar');
    expect(serialized).not.toContain('SecretCssToken');
    expect(serialized).not.toContain('HiddenSecretTerm');
    expect(serialized).not.toContain('AriaSecretWord');
    expect(serialized).not.toContain('DisplayNoneSecret');
    expect(serialized).not.toContain('HiddenFieldSecret');
    expect(serialized).not.toContain('秘密脚本词');
    expect(serialized).not.toContain('秘密隐藏词');
  });

  it('caps pageSummary at 220 characters even on verbose pages', () => {
    const longTitle = '这是一个非常长的网页标题用来测试摘要截断功能 '.repeat(15);
    const longHeading = 'VeryLongTechnicalHeadingIdentifier '.repeat(15);
    const doc = makeDoc(
      `<html><head><title>${longTitle}</title></head><body><h1>${longHeading}</h1></body></html>`,
      'https://docs.python.org/3/library/asyncio.html'
    );
    const bundle = extractWebpageContext(doc, null);
    expect(bundle.domainKind).toBe('docs');
    expect(bundle.pageSummary.length).toBeLessThanOrEqual(220);
  });
});

describe('Layer 2: Heuristic Bidirectional Rescorer', () => {
  it('resolves "name 我们开始吧" to "那么"', () => {
    const req = makeRequest([
      {
        id: 's0',
        raw: 'name',
        text: 'name',
        alternatives: ['name', '那么', '那没'],
        uncertain: true,
        userLocked: false,
        lang: 'en',
      },
      {
        id: 's1',
        raw: 'women',
        text: '我们',
        alternatives: ['我们'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
      },
      {
        id: 's2',
        raw: 'kdui',
        text: '开始',
        alternatives: ['开始'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
      },
      {
        id: 's3',
        raw: 'ba',
        text: '吧',
        alternatives: ['吧'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
      },
    ]);

    const patches = rescoreHeuristically(req);
    expect(patches).toEqual([
      { segmentId: 's0', newText: '那么', reason: 'heuristic-context' },
    ]);
  });

  it('resolves "把 user 的 name 改一下" to "name"', () => {
    const req = makeRequest([
      { id: 's0', raw: 'ba', text: '把', alternatives: ['把'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'user', text: 'user', alternatives: ['user'], uncertain: false, userLocked: false, lang: 'en' },
      { id: 's2', raw: 'de', text: '的', alternatives: ['的'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's3',
        raw: 'name',
        text: '那么',
        alternatives: ['那么', 'name', '那没'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      { id: 's4', raw: 'gd', text: '改', alternatives: ['改'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's5', raw: 'yixia', text: '一下', alternatives: ['一下'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);

    const patches = rescoreHeuristically(req);
    expect(patches).toEqual([
      { segmentId: 's3', newText: 'name', reason: 'heuristic-context' },
    ]);
  });

  it('resolves "这个 code 有 bug" to "code"', () => {
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's1',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code', '措辞'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      { id: 's2', raw: 'yz', text: '有', alternatives: ['有'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's3', raw: 'bug', text: 'bug', alternatives: ['bug'], uncertain: false, userLocked: false, lang: 'en' },
    ]);

    const patches = rescoreHeuristically(req);
    expect(patches).toEqual([
      { segmentId: 's1', newText: 'code', reason: 'heuristic-context' },
    ]);
  });

  it('resolves "答案是错的" (daan ui code) bidirectionally even across char-by-char segments', () => {
    const req = makeRequest(
      [
        { id: 's0a', raw: 'da', text: '答', alternatives: ['答'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's0b', raw: 'an', text: '案', alternatives: ['案'], uncertain: false, userLocked: false, lang: 'zh' },
        {
          id: 's1',
          raw: 'ui',
          text: 'UI',
          alternatives: ['UI', '是', '时', '事'],
          uncertain: true,
          userLocked: false,
          lang: 'en',
        },
        {
          id: 's2',
          raw: 'code',
          text: 'code',
          alternatives: ['code', '错的', '措辞'],
          uncertain: true,
          userLocked: false,
          lang: 'en',
        },
      ],
      { domainKind: 'github', pageSummary: 'github: UI issue' }
    );

    const patches = rescoreHeuristically(req);
    expect(patches).toEqual([
      { segmentId: 's1', newText: '是', reason: 'heuristic-context' },
      { segmentId: 's2', newText: '错的', reason: 'heuristic-context' },
    ]);
  });

  it('resolves bilingual homographs like, data, ai, go in both directions', () => {
    // like -> 立刻 vs like
    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'wm', text: '我们', alternatives: ['我们'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'like', text: 'like', alternatives: ['like', '立刻', '理科'], uncertain: true, userLocked: false, lang: 'en' },
          { id: 's2', raw: 'q', text: '去', alternatives: ['去'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's3', raw: 'xf', text: '修复', alternatives: ['修复'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: '立刻', reason: 'heuristic-context' }]);

    // data -> data vs 打他
    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'mock', text: 'mock', alternatives: ['mock'], uncertain: false, userLocked: false, lang: 'en' },
          { id: 's1', raw: 'data', text: '打他', alternatives: ['打他', 'data'], uncertain: true, userLocked: false, lang: 'zh' },
          { id: 's2', raw: 'zd', text: '字段', alternatives: ['字段'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: 'data', reason: 'heuristic-context' }]);

    // ai -> AI vs 爱
    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'bendi', text: '本地', alternatives: ['本地'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'ai', text: '爱', alternatives: ['爱', 'AI'], uncertain: true, userLocked: false, lang: 'zh' },
          { id: 's2', raw: 'moxk', text: '模型', alternatives: ['模型'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: 'AI', reason: 'heuristic-context' }]);

    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'wo', text: '我', alternatives: ['我'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'ai', text: 'AI', alternatives: ['AI', '爱'], uncertain: true, userLocked: false, lang: 'en' },
          { id: 's2', raw: 'ni', text: '你', alternatives: ['你'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: '爱', reason: 'heuristic-context' }]);

    // go -> Go vs 过
    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'ys', text: '用', alternatives: ['用'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'go', text: '过', alternatives: ['过', 'Go'], uncertain: true, userLocked: false, lang: 'zh' },
          { id: 's2', raw: 'yuyj', text: '语言', alternatives: ['语言'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: 'Go', reason: 'heuristic-context' }]);

    expect(
      rescoreHeuristically(
        makeRequest([
          { id: 's0', raw: 'kj', text: '看', alternatives: ['看'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'go', text: 'Go', alternatives: ['Go', '过'], uncertain: true, userLocked: false, lang: 'en' },
          { id: 's2', raw: 'le', text: '了', alternatives: ['了'], uncertain: false, userLocked: false, lang: 'zh' },
        ])
      )
    ).toEqual([{ segmentId: 's1', newText: '过', reason: 'heuristic-context' }]);
  });

  it('resolves contextual Chinese homophones (权利/权力/全力, 偏移/便宜, 重构)', () => {
    const reqRights = makeRequest([
      { id: 's0', raw: 'ys', text: '用户', alternatives: ['用户'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'xk', text: '行使', alternatives: ['行使'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's2', raw: 'hefa', text: '合法', alternatives: ['合法'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's3',
        raw: 'qrli',
        text: '权力',
        alternatives: ['权力', '权利', '全力'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
    ]);
    expect(rescoreHeuristically(reqRights)).toEqual([
      { segmentId: 's3', newText: '权利', reason: 'heuristic-context' },
    ]);

    const reqEffort = makeRequest([
      { id: 's0', raw: 'trdv', text: '团队', alternatives: ['团队'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's1',
        raw: 'qrli',
        text: '权利',
        alternatives: ['权利', '权力', '全力'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      { id: 's2', raw: 'yifu', text: '以赴', alternatives: ['以赴'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);
    expect(rescoreHeuristically(reqEffort)).toEqual([
      { segmentId: 's1', newText: '全力', reason: 'heuristic-context' },
    ]);

    const reqOffset = makeRequest(
      [
        { id: 's0', raw: 'glbc', text: '光标', alternatives: ['光标'], uncertain: false, userLocked: false, lang: 'zh' },
        {
          id: 's1',
          raw: 'pmyi',
          text: '便宜',
          alternatives: ['便宜', '偏移'],
          uncertain: true,
          userLocked: false,
          lang: 'zh',
        },
        { id: 's2', raw: 'le', text: '了', alternatives: ['了'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      { domainKind: 'code' }
    );
    expect(rescoreHeuristically(reqOffset)).toEqual([
      { segmentId: 's1', newText: '偏移', reason: 'heuristic-context' },
    ]);

    const reqRefactor = makeRequest(
      [
        { id: 's0', raw: 'xuyc', text: '需要', alternatives: ['需要'], uncertain: false, userLocked: false, lang: 'zh' },
        {
          id: 's1',
          raw: 'isgz',
          text: '重购',
          alternatives: ['重购', '重构'],
          uncertain: true,
          userLocked: false,
          lang: 'zh',
        },
        { id: 's2', raw: 'dmma', text: '代码', alternatives: ['代码'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      { domainKind: 'github' }
    );
    expect(rescoreHeuristically(reqRefactor)).toEqual([
      { segmentId: 's1', newText: '重构', reason: 'heuristic-context' },
    ]);
  });

  it('never modifies userLocked segments and guarantees outputs stay inside alternatives', () => {
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's1',
        raw: 'code',
        text: '错的',
        alternatives: ['错的', 'code'],
        uncertain: true,
        userLocked: true, // explicitly locked by user
        lang: 'zh',
      },
      { id: 's2', raw: 'yz', text: '有', alternatives: ['有'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's3', raw: 'bug', text: 'bug', alternatives: ['bug'], uncertain: false, userLocked: false, lang: 'en' },
    ]);

    expect(rescoreHeuristically(req)).toEqual([]);
  });
});

describe('Layer 2: Prompt Builder & Zero-Hallucination Patch Validator', () => {
  const sampleReq = makeRequest(
    [
      { id: 's0', raw: 'ba', text: '把', alternatives: ['把'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'user', text: 'user', alternatives: ['user'], uncertain: false, userLocked: false, lang: 'en' },
      { id: 's2', raw: 'de', text: '的', alternatives: ['的'], uncertain: false, userLocked: false, lang: 'zh' },
      {
        id: 's3',
        raw: 'name',
        text: '那么',
        alternatives: ['那么', 'name', '那没'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      {
        id: 's4',
        raw: 'ui',
        text: 'UI',
        alternatives: ['UI', '是'],
        uncertain: true,
        userLocked: true, // locked: must NOT appear as slot
        lang: 'en',
      },
    ],
    {
      domainKind: 'github',
      pageSummary: 'github: Fix user profile schema',
      leftContext: '在提交前请检查，',
    }
  );

  it('embeds only unlocked uncertain slots as [id: opt1 | opt2] alongside pageSummary and leftContext', () => {
    const prompt = buildRescorePrompt(sampleReq);
    expect(prompt).toContain('[s3: 那么 | name | 那没]');
    expect(prompt).not.toContain('[s4:');
    expect(prompt).not.toContain('[s0:');
    expect(prompt).toContain('github: Fix user profile schema');
    expect(prompt).toContain('在提交前请检查，');
  });

  it('parses markdown-fenced JSON and rejects any hallucinated or locked patches', () => {
    const rawOutput = [
      'Here is the JSON response:',
      '```json',
      JSON.stringify({
        patches: [
          { segmentId: 's3', newText: 'name' }, // legal
          { segmentId: 's4', newText: '是' }, // locked -> reject
          { segmentId: 's0', newText: '拿' }, // hallucinated alternative -> reject
          { segmentId: 's999', newText: 'name' }, // unknown segmentId -> reject
          { segmentId: 's3', newText: 'username' }, // duplicate + hallucinated -> reject
        ],
      }),
      '```',
    ].join('\n');

    const patches = parseAndValidatePatches(rawOutput, sampleReq);
    expect(patches).toEqual([{ segmentId: 's3', newText: 'name' }]);
  });

  it('rejects hallucinated newText on unlocked uncertain segment and survives malformed JSON', () => {
    expect(
      parseAndValidatePatches('{"patches":[{"segmentId":"s3","newText":"hallucinated"}]}', sampleReq)
    ).toEqual([]);
    expect(parseAndValidatePatches('Not valid JSON at all', sampleReq)).toEqual([]);
    expect(parseAndValidatePatches('', sampleReq)).toEqual([]);
  });
});

describe('Layer 2: SemanticRescorer & Backend Health', () => {
  const originalFetch = globalThis.fetch;
  const originalLanguageModel = (globalThis as Record<string, unknown>).LanguageModel;
  const originalAi = (globalThis as Record<string, unknown>).ai;

  beforeEach(() => {
    clearOllamaHealthCache();
  });

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalLanguageModel === undefined) {
      delete (globalThis as Record<string, unknown>).LanguageModel;
    } else {
      (globalThis as Record<string, unknown>).LanguageModel = originalLanguageModel;
    }
    if (originalAi === undefined) {
      delete (globalThis as Record<string, unknown>).ai;
    } else {
      (globalThis as Record<string, unknown>).ai = originalAi;
    }
    clearOllamaHealthCache();
    vi.restoreAllMocks();
  });

  it('lazily creates and reuses Chrome LanguageModel session when available', async () => {
    const promptSpy = vi.fn(async () => '{"patches":[{"segmentId":"s1","newText":"code"}]}');
    const createSpy = vi.fn(async () => ({ prompt: promptSpy }));
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: vi.fn(async () => 'available'),
      create: createSpy,
    };

    const rescorer = new SemanticRescorer();
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'code', text: '错的', alternatives: ['错的', 'code'], uncertain: true, userLocked: false, lang: 'zh' },
    ]);

    const r1 = await rescorer.rescore(req);
    const r2 = await rescorer.rescore({ ...req, requestId: 'req-2' });

    expect(r1.backendUsed).toBe('chrome-builtin');
    expect(r1.patches).toEqual([{ segmentId: 's1', newText: 'code' }]);
    expect(r2.backendUsed).toBe('chrome-builtin');
    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(promptSpy).toHaveBeenCalledTimes(2);
  });

  it('uses stateless session.clone() + destroy() per request to prevent Gemini Nano context bloat', async () => {
    const basePromptSpy = vi.fn(async () => '{"patches":[]}');
    const clonedPromptSpy = vi.fn(async () => '{"patches":[{"segmentId":"s1","newText":"code"}]}');
    const clonedDestroySpy = vi.fn();
    const cloneSpy = vi.fn(async () => ({
      prompt: clonedPromptSpy,
      destroy: clonedDestroySpy,
    }));
    const createSpy = vi.fn(async () => ({
      prompt: basePromptSpy,
      clone: cloneSpy,
      destroy: vi.fn(),
    }));
    const availabilitySpy = vi.fn(async () => 'available');
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: availabilitySpy,
      create: createSpy,
    };

    const rescorer = new SemanticRescorer();
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'code', text: '错的', alternatives: ['错的', 'code'], uncertain: true, userLocked: false, lang: 'zh' },
    ]);

    const r1 = await rescorer.rescore(req);
    const r2 = await rescorer.rescore({ ...req, requestId: 'req-2' });

    expect(r1.backendUsed).toBe('chrome-builtin');
    expect(r1.patches).toEqual([{ segmentId: 's1', newText: 'code' }]);
    expect(r2.backendUsed).toBe('chrome-builtin');
    expect(availabilitySpy).toHaveBeenCalledWith({
      expectedOutputs: [{ type: 'text', languages: ['en'] }],
    });
    expect(createSpy).toHaveBeenCalledWith({
      expectedOutputs: [{ type: 'text', languages: ['en'] }],
    });
    expect(createSpy).toHaveBeenCalledTimes(1);
    expect(cloneSpy).toHaveBeenCalledTimes(2);
    expect(clonedPromptSpy).toHaveBeenCalledTimes(2);
    expect(clonedDestroySpy).toHaveBeenCalledTimes(2);
    expect(basePromptSpy).not.toHaveBeenCalled();
  });

  it('falls back to globalThis.ai.languageModel when globalThis.LanguageModel is absent', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    const promptSpy = vi.fn(async () => '{"patches":[{"segmentId":"s1","newText":"code"}]}');
    (globalThis as Record<string, unknown>).ai = {
      languageModel: {
        capabilities: vi.fn(async () => ({ available: 'readily' })),
        create: vi.fn(async () => ({ prompt: promptSpy })),
      },
    };

    const rescorer = new SemanticRescorer();
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'code', text: '错的', alternatives: ['错的', 'code'], uncertain: true, userLocked: false, lang: 'zh' },
    ]);

    const r = await rescorer.rescore(req);
    expect(r.backendUsed).toBe('chrome-builtin');
    expect(r.patches).toEqual([{ segmentId: 's1', newText: 'code' }]);
    expect(promptSpy).toHaveBeenCalledTimes(1);
  });

  it('calls Ollama with expected payload and applies negative-cache cooldown when offline', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    const fetchMock = vi.fn(async () => {
      throw new Error('connect ECONNREFUSED 127.0.0.1:11434');
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const rescorer = new SemanticRescorer({ ollamaCooldownMs: 30_000 });
    const req = makeRequest([
      { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'code', text: '错的', alternatives: ['错的', 'code'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 's2', raw: 'yz', text: '有', alternatives: ['有'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's3', raw: 'bug', text: 'bug', alternatives: ['bug'], uncertain: false, userLocked: false, lang: 'en' },
    ]);

    const res1 = await rescorer.rescore(req);
    expect(res1.backendUsed).toBe('heuristic');
    expect(res1.patches).toEqual([
      { segmentId: 's1', newText: 'code', reason: 'heuristic-context' },
    ]);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    // Second call within cooldown should NOT hit fetch at all
    const res2 = await rescorer.rescore({ ...req, requestId: 'req-2' });
    expect(res2.backendUsed).toBe('heuristic');
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('queries Ollama /api/generate with stream=false, format=json, temperature=0, num_predict=96', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    const fetchMock = vi.fn(async () => ({
      ok: true,
      json: async () => ({
        response: '{"patches":[{"segmentId":"s1","newText":"code"}]}',
      }),
    }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const rescorer = new SemanticRescorer();
    const req = makeRequest(
      [
        { id: 's0', raw: 'vege', text: '这个', alternatives: ['这个'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's1', raw: 'code', text: '错的', alternatives: ['错的', 'code'], uncertain: true, userLocked: false, lang: 'zh' },
      ],
      {
        settings: {
          aiBackend: 'ollama',
          ollamaUrl: 'http://127.0.0.1:11434',
          ollamaModel: 'qwen2.5:0.5b',
        },
      }
    );

    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('ollama');
    expect(res.patches).toEqual([{ segmentId: 's1', newText: 'code' }]);
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('http://127.0.0.1:11434/api/generate');
    const body = JSON.parse(init.body as string);
    expect(body).toMatchObject({
      model: 'qwen2.5:0.5b',
      stream: false,
      format: 'json',
      options: { temperature: 0, num_predict: 96 },
    });
  });

  it('enforces strict AbortController timeout on hanging Ollama and falls back to heuristic', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    let aborted = false;
    globalThis.fetch = vi.fn((_url: string, init?: RequestInit) => {
      return new Promise((_, reject) => {
        init?.signal?.addEventListener('abort', () => {
          aborted = true;
          reject(new Error('Aborted'));
        });
      });
    }) as unknown as typeof fetch;

    const rescorer = new SemanticRescorer({ ollamaTimeoutMs: 25 });
    const req = makeRequest(
      [
        { id: 's0', raw: 'name', text: 'name', alternatives: ['name', '那么'], uncertain: true, userLocked: false, lang: 'en' },
        { id: 's1', raw: 'wm', text: '我们', alternatives: ['我们'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      {
        settings: {
          aiBackend: 'ollama',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    const res = await rescorer.rescore(req);
    expect(aborted).toBe(true);
    expect(res.backendUsed).toBe('heuristic');
    expect(res.patches).toEqual([
      { segmentId: 's0', newText: '那么', reason: 'heuristic-context' },
    ]);
  });

  it('enforces strict timeout on hanging Chrome LanguageModel and falls back to heuristic', async () => {
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: async () => 'available',
      create: async () => ({
        prompt: () => new Promise<string>(() => {}), // never resolves
      }),
    };

    const rescorer = new SemanticRescorer({ chromeTimeoutMs: 25 });
    const req = makeRequest(
      [
        { id: 's0', raw: 'name', text: 'name', alternatives: ['name', '那么'], uncertain: true, userLocked: false, lang: 'en' },
        { id: 's1', raw: 'women', text: '我们', alternatives: ['我们'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      {
        settings: {
          aiBackend: 'chrome-builtin',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('heuristic');
    expect(res.patches).toEqual([
      { segmentId: 's0', newText: '那么', reason: 'heuristic-context' },
    ]);
  });

  it('checks backend health accurately', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      json: async () => ({ models: [{ name: 'qwen2.5:0.5b' }] }),
    })) as unknown as typeof fetch;

    const status = await checkBackendHealth('http://127.0.0.1:11434', 'qwen2.5:0.5b');
    expect(status.chromeBuiltinAvailable).toBe(false);
    expect(status.openjevReachable).toBe(false);
    expect(status.ollamaReachable).toBe(true);
    expect(status.activePreferred).toBe('ollama');
  });

  it('builds OpenJev /v1/systemone payload, enforces 0% hallucination, and applies calibrated confidence gating', () => {
    const req = makeRequest([
      { id: 's0', raw: 'ba', text: '把', alternatives: ['把', 'ba'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'user', text: 'user', alternatives: ['user'], uncertain: false, userLocked: false, lang: 'en' },
      { id: 's2', raw: 'de', text: '的', alternatives: ['的', '得', 'de'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's3', raw: 'name', text: '那么', alternatives: ['那么', 'name', '那没'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 's4', raw: 'gd', text: '该', alternatives: ['该', '改', '盖', 'gd'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 's5', raw: 'yixx', text: '一下', alternatives: ['一下', 'yixx'], uncertain: false, userLocked: true, lang: 'zh' },
    ]);

    const payload = buildOpenJevRequest(req, 'openjev-local', false);
    expect(payload).not.toBeNull();
    expect(Object.keys(payload!.questions)).toEqual(['s3', 's4']);
    // Raw Xiaohe escape hatch 'gd' stripped from Chinese slot options
    expect(payload!.questions.s4.options).toEqual(['该', '改', '盖']);
    expect(payload!.questions.s3.prefix).toContain('把 user 的');
    expect(payload!.questions.s3.suffix).toContain('该一下');

    const patches = parseOpenJevResponse(
      {
        answers: {
          s3: { type: 'choice', answer: 'name', confidence: 0.91, probabilities: { 那么: 0.07, name: 0.91, 那没: 0.02 } },
          s4: { type: 'choice', answer: '改', confidence: 0.42, probabilities: { 该: 0.41, 改: 0.42, 盖: 0.17 } },
          s5: { type: 'choice', answer: 'yixx', confidence: 0.99 }, // locked -> must skip
          s0: { type: 'choice', answer: 'hallucinated', confidence: 0.99 }, // not in alternatives -> must skip
        },
      },
      req,
      0.55
    );

    // s3 passes (>=0.55), s4 filtered by confidence gate (<0.55), s5 locked, s0 hallucinated
    expect(patches).toEqual([
      { segmentId: 's3', newText: 'name', reason: 'openjev-direct-readout', confidence: 0.91 },
    ]);
  });

  it('calls local OpenJev /v1/systemone backend and reports health when OpenJev is reachable', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    clearOpenJevHealthCache();

    const fetchMock = vi.fn(async (url: string) => {
      if (url.endsWith('/health')) {
        return {
          ok: true,
          json: async () => ({ status: 'ok', service: 'openjev', model: 'qwen2.5-0.5b', mode: 'logprob' }),
        };
      }
      if (url.endsWith('/v1/systemone')) {
        return {
          ok: true,
          json: async () => ({
            model: 'qwen2.5-0.5b',
            mode: 'logprob',
            answers: {
              s1: { type: 'choice', answer: '反映', confidence: 0.88, probabilities: { 反应: 0.12, 反映: 0.88 } },
            },
          }),
        };
      }
      throw new Error('offline');
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const health = await checkBackendHealth('http://127.0.0.1:11434', 'qwen2.5:0.5b', 'http://127.0.0.1:8765');
    expect(health.openjevReachable).toBe(true);
    expect(health.activePreferred).toBe('openjev');

    const rescorer = new SemanticRescorer();
    const req = makeRequest(
      [
        { id: 's0', raw: 'ruui', text: '如实', alternatives: ['如实'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's1', raw: 'fjyk', text: '反应', alternatives: ['反应', '反映'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's2', raw: 'wfti', text: '问题', alternatives: ['问题'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      {
        settings: {
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          openjevModel: 'openjev-local',
          openjevMinConfidence: 0.55,
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('openjev');
    expect(res.patches).toEqual([
      { segmentId: 's1', newText: '反映', reason: 'openjev-direct-readout', confidence: 0.88 },
    ]);
  });

  it('sends up to 8 options to OpenJev, accepts strong >=2.5x relative winners, and prioritizes online OpenJev in auto mode', async () => {
    clearOpenJevHealthCache();
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: vi.fn(async () => 'available'),
      create: vi.fn(async () => ({ prompt: vi.fn(async () => '{"patches":[]}') })),
    };

    const req = makeRequest(
      [
        {
          id: 's0',
          raw: 'viiu',
          text: '指出',
          alternatives: ['指出', '支出', '直出', '之出', '知出', '只出', '制出', '至出', '治出'],
          uncertain: false,
          userLocked: false,
          lang: 'zh',
        },
      ],
      {
        settings: {
          aiBackend: 'auto',
          openjevUrl: 'http://127.0.0.1:8765',
          openjevModel: 'openjev-local',
          openjevMinConfidence: 0.55,
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    const payload = buildOpenJevRequest(req, 'openjev-local', true);
    expect(payload).not.toBeNull();
    expect(payload!.questions.s0.options.length).toBe(8);
    expect(payload!.questions.s0.options).toContain('直出');

    // Winner at 0.46 vs current at 0.10 (4.6x lead >= 2.5x) passes smart relative-lead gate among 8 options
    const relPatches = parseOpenJevResponse(
      {
        answers: {
          s0: {
            type: 'choice',
            answer: '直出',
            confidence: 0.46,
            probabilities: { 指出: 0.10, 直出: 0.46, 支出: 0.14 },
          },
        },
      },
      req,
      0.55
    );
    expect(relPatches).toEqual([
      { segmentId: 's0', newText: '直出', reason: 'openjev-direct-readout', confidence: 0.46 },
    ]);

    // In 'auto' mode, when OpenJev is configured and online, OpenJev runs ahead of Chrome Built-in
    globalThis.fetch = vi.fn(async (url: string) => {
      if (url.endsWith('/v1/systemone')) {
        return {
          ok: true,
          json: async () => ({
            answers: {
              s0: { type: 'choice', answer: '直出', confidence: 0.82, probabilities: { 指出: 0.12, 直出: 0.82 } },
            },
          }),
        };
      }
      throw new Error('unexpected');
    }) as unknown as typeof fetch;

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('openjev');
    expect(res.patches[0]?.newText).toBe('直出');
  });

  it('builds and validates Pass-1 N-Best lattice span requests with 0% hallucination and returns spanPatches', async () => {
    clearOpenJevHealthCache();
    const req = makeRequest(
      [
        { id: 'seg-0', raw: 'vijp', text: '直接', alternatives: ['直接'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 'seg-1', raw: 'dmfu', text: '颠覆', alternatives: ['颠覆', '垫付'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-2', raw: 'vitn', text: '纸条', alternatives: ['纸条', '枝条'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-3', raw: 'ui', text: '是', alternatives: ['是', '时', '事'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 'seg-4', raw: 'rivi', text: '日志', alternatives: ['日志'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      {
        spanCandidates: [
          {
            spanId: 'span:1..3',
            startSegIndex: 1,
            endSegIndex: 3,
            raw: 'dmfuvitnui',
            currentText: '颠覆纸条是',
            alternatives: ['颠覆纸条是', '点复制调试', '电复制调试'],
            alternativeSegments: {
              点复制调试: [
                { raw: 'dm', text: '点' },
                { raw: 'fuvi', text: '复制' },
                { raw: 'tnui', text: '调试' },
              ],
            },
          },
        ],
        settings: {
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          openjevModel: 'openjev-local',
          openjevMinConfidence: 0.55,
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    const spanPayload = buildOpenJevSpanRequest(req, 'openjev-local');
    expect(spanPayload).not.toBeNull();
    expect(spanPayload!.questions['span:1..3'].options).toEqual(['颠覆纸条是', '点复制调试', '电复制调试']);
    expect(spanPayload!.questions['span:1..3'].prefix).toBe('直接');
    expect(spanPayload!.questions['span:1..3'].suffix).toBe('日志');

    // Hallucinated option outside alternatives must be strictly rejected
    const badPatches = parseOpenJevSpanResponse(
      { answers: { 'span:1..3': { answer: '胡编乱造字', confidence: 0.99 } } },
      req,
      0.55
    );
    expect(badPatches).toEqual([]);

    // Valid option returns spanPatch with exact re-segmented breakdown
    globalThis.fetch = vi.fn(async (url: string) => {
      if (url.endsWith('/v1/systemone')) {
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:1..3': {
                type: 'choice',
                answer: '点复制调试',
                confidence: 0.94,
                probabilities: { 颠覆纸条是: 0.03, 点复制调试: 0.94, 电复制调试: 0.03 },
              },
            },
          }),
        };
      }
      throw new Error('unexpected');
    }) as unknown as typeof fetch;

    const rescorer = new SemanticRescorer();
    const res = await rescorer.rescore(req);
    expect(res.backendUsed).toBe('openjev');
    expect(res.spanPatches).toEqual([
      {
        spanId: 'span:1..3',
        startSegIndex: 1,
        endSegIndex: 3,
        newText: '点复制调试',
        newSegments: [
          { raw: 'dm', text: '点' },
          { raw: 'fuvi', text: '复制' },
          { raw: 'tnui', text: '调试' },
        ],
        reason: 'openjev-nbest-lattice',
        confidence: 0.94,
      },
    ]);
  });
});

describe('Background Service Worker message & command handlers', () => {
  const originalChrome = (globalThis as Record<string, unknown>).chrome;
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalChrome === undefined) {
      delete (globalThis as Record<string, unknown>).chrome;
    } else {
      (globalThis as Record<string, unknown>).chrome = originalChrome;
    }
    vi.restoreAllMocks();
  });

  it('handles RESCORE_CLAUSE, GET_BACKEND_STATUS, SETTINGS_UPDATED broadcast, and _execute_toggle command', async () => {
    const sendMessage = vi.fn(async (tabId: number) => {
      if (tabId === 2) throw new Error('Receiving end does not exist');
      return undefined;
    });
    const query = vi.fn(async (filter: { active?: boolean }) =>
      filter.active ? [{ id: 1 }] : [{ id: 1 }, { id: 2 }]
    );

    (globalThis as Record<string, unknown>).chrome = {
      tabs: { query, sendMessage },
    };
    globalThis.fetch = vi.fn(async () => ({
      ok: true,
      json: async () => ({ models: [{ name: 'qwen2.5:0.5b' }] }),
    })) as unknown as typeof fetch;

    const rescoreResp = await handleRuntimeMessage({
      type: 'RESCORE_CLAUSE',
      payload: makeRequest(
        [
          { id: 's0', raw: 'name', text: 'name', alternatives: ['name', '那么'], uncertain: true, userLocked: false, lang: 'en' },
          { id: 's1', raw: 'women', text: '我们', alternatives: ['我们'], uncertain: false, userLocked: false, lang: 'zh' },
        ],
        {
          settings: {
            aiBackend: 'heuristic',
            ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
            ollamaModel: DEFAULT_SETTINGS.ollamaModel,
          },
        }
      ),
    });

    expect(rescoreResp).toMatchObject({
      requestId: 'req-1',
      backendUsed: 'heuristic',
      patches: [{ segmentId: 's0', newText: '那么' }],
    });

    const healthResp = await handleRuntimeMessage({
      type: 'GET_BACKEND_STATUS',
      payload: { ollamaUrl: 'http://127.0.0.1:11434', ollamaModel: 'qwen2.5:0.5b' },
    });
    expect(healthResp).toMatchObject({
      ollamaReachable: true,
      activePreferred: 'ollama',
    });

    const settingsResp = await handleRuntimeMessage({
      type: 'SETTINGS_UPDATED',
      payload: { ...DEFAULT_SETTINGS },
    });
    expect(settingsResp).toEqual({ ok: true });
    expect(sendMessage).toHaveBeenCalledTimes(2);

    await handleCommand('_execute_toggle');
    expect(sendMessage).toHaveBeenCalledWith(1, { type: 'TOGGLE_TAB_IME_STATE' });
  });

  it('extracts tail recentContext & topHotwords from real 21-level ChatGPT footer + sibling <main> DOM topology', () => {
    const oldNoise = '早期历史对话关于天气和早餐安排。'.repeat(40);
    // Exact nesting depth measured live on chatgpt.com: form at depth 7, footer at depth 18, <main> sibling at depth 21
    const wrap = (inner: string, n: number): string =>
      n <= 0 ? inner : `<div>${wrap(inner, n - 1)}</div>`;
    const composerInsideFooter = wrap(
      `<footer>${wrap(`<form>${wrap('<textarea id="mobile-composer-prompt" aria-label="Chat with ChatGPT"></textarea>', 6)}</form>`, 10)}</footer>`,
      2
    );
    const html = `
      <!doctype html>
      <html>
        <head><title>ChatGPT · 技术架构讨论</title></head>
        <body>
          <div id="web-mobile-root">
            <div><div><div>
              <main>
                <div class="thread-container">
                  <article data-testid="conversation-turn-1"><p>${oldNoise}</p></article>
                  <article data-testid="conversation-turn-2">
                    <p>刚刚我们把 <code>LangGraph</code> 和 <code>OpenJev</code> 接入了忘筌输入法，接下来可以试试量子纠缠态和 DeepSeek 的对比。</p>
                  </article>
                </div>
              </main>
              ${composerInsideFooter}
            </div></div></div>
          </div>
        </body>
      </html>
    `;
    const doc = makeDoc(html, 'https://chatgpt.com/c/demo');
    const composer = doc.getElementById('mobile-composer-prompt');
    const bundle = extractWebpageContext(doc, composer, ['忘筌']);

    // Tail-first traversal grabs the LATEST reply rather than the oldest turn
    expect(bundle.recentContext).toContain('LangGraph');
    expect(bundle.recentContext).toContain('OpenJev');
    expect(bundle.recentContext).toContain('量子纠缠态');
    expect(bundle.recentContext).toContain('DeepSeek');
    // Both Chinese & English proper nouns appear in topHotwords & Layer 1 maps
    expect(bundle.topHotwords).toContain('忘筌');
    expect(bundle.topHotwords?.some((w) => w === 'LangGraph' || w === 'OpenJev' || w === 'DeepSeek')).toBe(true);
    expect(bundle.enMap['langgraph']).toBe('LangGraph');
    expect(bundle.enMap['deepseek']).toBe('DeepSeek');
    expect(Object.values(bundle.zhMap).flat()).toContain('忘筌');

    // OpenJev Pass 1, Pass 2, and LLM prompt all include Keywords & Context lines
    const req = makeRequest(
      [
        { id: 's0', raw: 'womf', text: '我们', alternatives: ['我们'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's1', raw: 'whqr', text: '王权', alternatives: ['王权', '忘筌'], uncertain: true, userLocked: false, lang: 'zh' },
      ],
      {
        pageSummary: bundle.pageSummary,
        recentContext: bundle.recentContext,
        hotwords: bundle.topHotwords,
        spanCandidates: [
          {
            spanId: 'span:0..1',
            startSegIndex: 0,
            endSegIndex: 1,
            raw: 'womfwhqr',
            currentText: '我们王权',
            alternatives: ['我们王权', '我们忘筌'],
          },
        ],
      }
    );

    const pass2Payload = buildOpenJevRequest(req, 'qwen2.5-0.5b', true);
    expect(pass2Payload?.state).toContain('Keywords:');
    expect(pass2Payload?.state).toContain('忘筌');
    expect(pass2Payload?.state).toContain('Context:');
    expect(pass2Payload?.state).toContain('LangGraph');

    const pass1Payload = buildOpenJevSpanRequest(req, 'qwen2.5-0.5b');
    expect(pass1Payload?.state).toContain('Keywords:');
    expect(pass1Payload?.state).toContain('Context:');
    expect(pass1Payload?.state).toContain('DeepSeek');

    const llmPrompt = buildRescorePrompt(req);
    expect(llmPrompt).toContain('Keywords:');
    expect(llmPrompt).toContain('Context:');
  });
});

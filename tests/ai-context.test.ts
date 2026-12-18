// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { rescoreHeuristically } from '../src/ai/heuristic-rescorer';
import {
  buildRescorePrompt,
  getAmbiguousSegments,
  hasAmbiguousSegments,
  parseAndValidatePatches,
} from '../src/ai/prompt';
import {
  SemanticRescorer,
  checkBackendHealth,
  clearOllamaHealthCache,
  clearOpenJevHealthCache,
} from '../src/ai/rescorer';
import {
  applySpanPatchesToRequest,
  buildOpenJevRequest,
  buildOpenJevSpanRequest,
  cleanOptionsForSlot,
  getOpenJevTargetSlots,
  isSettledAiSegment,
  parseOpenJevResponse,
  parseOpenJevResponseWithConfirmations,
  parseOpenJevSpanResponse,
} from '../src/ai/openjev';
import {
  clearInFlightRescores,
  handleCommand,
  handleRuntimeMessage,
  rescorer as swRescorer,
} from '../src/background/service-worker';
import {
  chineseTermToXiaohe,
  detectDomainKind,
  extractWebpageContext,
} from '../src/context/extractor';
import { DEFAULT_SETTINGS, isCasingOnlyEnSegment } from '../src/shared/constants';
import type { RescoreRequest, RescoreResponse, RescoreSegmentInput } from '../src/shared/types';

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
      {
        segmentId: 's3',
        newText: 'name',
        reason: 'openjev-direct-readout',
        confidence: 0.91,
        probabilities: { name: 0.91, 那么: 0.07, 那没: 0.02 },
      },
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
      {
        segmentId: 's1',
        newText: '反映',
        reason: 'openjev-direct-readout',
        confidence: 0.88,
        probabilities: { 反映: 0.88, 反应: 0.12 },
      },
    ]);
  });

  it('sends up to 8 options to OpenJev, accepts strong >=2.5x relative winners, and prioritizes online OpenJev in auto mode', async () => {
    clearOpenJevHealthCache();
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: vi.fn(async () => 'available'),
      create: vi.fn(async () => ({ prompt: vi.fn(async () => '{"patches":[]}') })),
    };

    const reqNoRight = makeRequest(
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

    const req = makeRequest(
      [
        reqNoRight.segments[0],
        {
          id: 's1',
          raw: 'de',
          text: '的',
          alternatives: ['的'],
          uncertain: false,
          userLocked: true,
          lang: 'zh',
        },
      ],
      {
        settings: reqNoRight.settings,
      }
    );

    const payload = buildOpenJevRequest(req, 'openjev-local', true);
    expect(payload).not.toBeNull();
    expect(payload!.questions.s0.options.length).toBe(9);
    expect(payload!.questions.s0.options).toContain('直出');

    // Without right context (mid-clause pause, suffix === ""), 0.46 relative lead MUST NOT prematurely lock
    const blockedWithoutRight = parseOpenJevResponse(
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
      reqNoRight,
      0.55
    );
    expect(blockedWithoutRight).toEqual([]);

    // Winner at 0.46 vs current at 0.10 (4.6x lead >= 2.5x) passes smart relative-lead gate when right context exists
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
      {
        segmentId: 's0',
        newText: '直出',
        reason: 'openjev-direct-readout',
        confidence: 0.46,
        probabilities: { 直出: 0.46, 支出: 0.14, 指出: 0.1 },
      },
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
        probabilities: { 点复制调试: 0.94, 电复制调试: 0.03, 颠覆纸条是: 0.03 },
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
    expect(sendMessage).toHaveBeenCalledWith(1, { type: 'GET_TAB_IME_STATE' });
    expect(sendMessage).toHaveBeenCalledWith(1, { type: 'TOGGLE_TAB_IME_STATE' });

    // When active frame responds with current active state, _execute_toggle broadcasts explicit boolean
    const stateAwareSendMessage = vi.fn(async (_tabId: number, msg: { type: string }) => {
      if (msg.type === 'GET_TAB_IME_STATE') return { active: true };
      return undefined;
    });
    (globalThis as Record<string, unknown>).chrome = {
      tabs: { query, sendMessage: stateAwareSendMessage },
    };
    await handleCommand('_execute_toggle');
    expect(stateAwareSendMessage).toHaveBeenNthCalledWith(1, 1, { type: 'GET_TAB_IME_STATE' });
    expect(stateAwareSendMessage).toHaveBeenNthCalledWith(2, 1, {
      type: 'TOGGLE_TAB_IME_STATE',
      payload: { active: false },
    });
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

describe('Batch 2 Hardening: Heuristic Protection, Rescorer Health/Cooldown, Hotword Poisoning, & Chained OpenJev', () => {
  const originalFetch = globalThis.fetch;
  const originalLanguageModel = (globalThis as Record<string, unknown>).LanguageModel;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalLanguageModel === undefined) {
      delete (globalThis as Record<string, unknown>).LanguageModel;
    } else {
      (globalThis as Record<string, unknown>).LanguageModel = originalLanguageModel;
    }
    clearOpenJevHealthCache();
    clearOllamaHealthCache();
    vi.restoreAllMocks();
  });

  it('protects confident (uncertain=false) segments and never turns hcde "好的" into "好得"', () => {
    const confidentGoodAtEnd = makeRequest([
      { id: 's0', raw: 'hc', text: '好', alternatives: ['好', '号'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'de', text: '的', alternatives: ['的', '得', '地'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);
    expect(rescoreHeuristically(confidentGoodAtEnd)).toEqual([]);

    const uncertainGoodBeforeComma = makeRequest([
      { id: 's0', raw: 'hc', text: '好', alternatives: ['好'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'de', text: '的', alternatives: ['的', '得', '地'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 's2', raw: '，', text: '，', alternatives: ['，'], uncertain: false, userLocked: false, lang: 'punct' },
    ]);
    expect(rescoreHeuristically(uncertainGoodBeforeComma)).toEqual([]);

    // Actual degree/complement context ("跑得很快") STILL fixes uncertain "的" -> "得"
    const runFast = makeRequest([
      { id: 's0', raw: 'pc', text: '跑', alternatives: ['跑'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'de', text: '的', alternatives: ['的', '得', '地'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 's2', raw: 'hfkk', text: '很快', alternatives: ['很快'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);
    expect(rescoreHeuristically(runFast)).toEqual([
      { segmentId: 's1', newText: '得', reason: 'heuristic-context' },
    ]);

    // Confident non-homograph English word with accidental Chinese alt ("push" -> "普丧") stays untouched
    const confidentEn = makeRequest([
      { id: 's0', raw: 'dama', text: '代码', alternatives: ['代码'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'push', text: 'push', alternatives: ['push', '普丧'], uncertain: false, userLocked: false, lang: 'en' },
      { id: 's2', raw: 'dc', text: '到', alternatives: ['到'], uncertain: false, userLocked: false, lang: 'zh' },
    ]);
    expect(rescoreHeuristically(confidentEn)).toEqual([]);
  });

  it('returns empty patches on fallback when !hasAmbiguousSegments, orders openjev ahead of chrome-builtin, isolates health probe, and uses 5s cooldown', async () => {
    delete (globalThis as Record<string, unknown>).LanguageModel;
    globalThis.fetch = vi.fn(async () => {
      throw new Error('offline');
    }) as unknown as typeof fetch;

    const nowSpy = vi.spyOn(Date, 'now').mockReturnValue(10_000);
    const rescorer = new SemanticRescorer();
    const unambiguousReq = makeRequest(
      [
        { id: 's0', raw: 'hc', text: '好', alternatives: ['好', '号'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's1', raw: 'de', text: '的', alternatives: ['的', '得', '地'], uncertain: false, userLocked: false, lang: 'zh' },
      ],
      {
        settings: {
          aiBackend: 'openjev',
          openjevUrl: 'http://127.0.0.1:8765',
          openjevModel: 'openjev-local',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );
    const fallbackRes = await rescorer.rescore(unambiguousReq);
    expect(fallbackRes.backendUsed).toBe('heuristic');
    expect(fallbackRes.patches).toEqual([]);

    // Cooldown recovery after 5_000ms (not 30_000ms)
    let systemOneCalls = 0;
    globalThis.fetch = vi.fn(async (url: string) => {
      if (url.endsWith('/v1/systemone')) {
        systemOneCalls++;
        return {
          ok: true,
          json: async () => ({
            answers: { s0: { type: 'choice', answer: '直出', confidence: 0.9 } },
          }),
        };
      }
      if (url.endsWith('/health')) {
        return {
          ok: true,
          json: async () => ({ status: 'ok', service: 'openjev', ready: true, model: 'qwen2.5' }),
        };
      }
      throw new Error('unexpected');
    }) as unknown as typeof fetch;

    const ambigReq = makeRequest(
      [
        {
          id: 's0',
          raw: 'viiu',
          text: '指出',
          alternatives: ['指出', '直出'],
          uncertain: true,
          userLocked: false,
          lang: 'zh',
        },
      ],
      {
        settings: {
          aiBackend: 'auto',
          openjevUrl: 'http://127.0.0.1:8765',
          openjevModel: 'openjev-local',
          ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
          ollamaModel: DEFAULT_SETTINGS.ollamaModel,
        },
      }
    );

    // Within 5s cooldown -> still skipped
    nowSpy.mockReturnValue(14_000);
    await rescorer.rescore(ambigReq);
    expect(systemOneCalls).toBe(0);

    // At 5.1s -> OpenJev is retried and succeeds!
    nowSpy.mockReturnValue(15_100);
    const recovered = await rescorer.rescore(ambigReq);
    expect(recovered.backendUsed).toBe('openjev');
    expect(recovered.patches[0]?.newText).toBe('直出');
    expect(systemOneCalls).toBe(1);

    // Failed popup health probe must NOT blacklist live rescore(), and when both OpenJev & Chrome Built-in
    // are healthy, activePreferred chooses 'openjev' first.
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: vi.fn(async () => 'available'),
      create: vi.fn(async () => ({ prompt: vi.fn(async () => '{"patches":[]}') })),
    };
    let failHealth = true;
    let sawHealthTimeout = 0;
    globalThis.fetch = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.endsWith('/health')) {
        if (init?.signal) sawHealthTimeout = 2000;
        if (failHealth) throw new Error('slow health probe');
        return {
          ok: true,
          json: async () => ({ status: 'ok', service: 'openjev', ready: true, model: 'qwen2.5' }),
        };
      }
      if (url.endsWith('/v1/systemone')) {
        return {
          ok: true,
          json: async () => ({
            answers: { s0: { type: 'choice', answer: '直出', confidence: 0.91 } },
          }),
        };
      }
      throw new Error('unexpected');
    }) as unknown as typeof fetch;

    const failedHealth = await checkBackendHealth(DEFAULT_SETTINGS.ollamaUrl, 'http://127.0.0.1:8765');
    expect(failedHealth.openjevReachable).toBe(false);
    expect(sawHealthTimeout).toBe(2000);
    // Live rescore still works immediately without 30s blacklist!
    const liveRes = await rescorer.rescore(ambigReq);
    expect(liveRes.backendUsed).toBe('openjev');

    failHealth = false;
    const bothHealthy = await checkBackendHealth(DEFAULT_SETTINGS.ollamaUrl, 'http://127.0.0.1:8765');
    expect(bothHealthy.openjevReachable).toBe(true);
    expect(bothHealthy.chromeBuiltinAvailable).toBe(true);
    expect(bothHealthy.activePreferred).toBe('openjev');
  });

  it('prevents chat typo discussion phrases from poisoning scraped zhMap and topHotwords while preserving customHotwords', () => {
    const doc = makeDoc(
      `<!doctype html>
      <html>
        <head><title>输入法排查讨论</title></head>
        <body>
          <div class="msg">刚才打出「令外」、「资上屏」、「案删除」、「好得」、「地一个资」、「候选此」这些问题</div>
          <div class="msg">请查一下候选此怎么触发的</div>
          <textarea id="composer"></textarea>
        </body>
      </html>`,
      'https://chat.example.com/room/1'
    );

    const bundle = extractWebpageContext(doc, doc.getElementById('composer'), ['忘筌', 'VoidInput']);
    const scrapedTerms = Object.values(bundle.scrapedZhMap ?? {}).flat();
    for (const poisoned of ['令外', '资上屏', '案删除', '好得', '地一个资', '候选此']) {
      expect(scrapedTerms).not.toContain(poisoned);
      expect(bundle.topHotwords).not.toContain(poisoned);
    }
    expect(Object.values(bundle.customZhMap ?? {}).flat()).toContain('忘筌');
    expect(bundle.topHotwords).toContain('忘筌');
  });

  it('disables strongRelativeWin shortcut when suffix === "" (both responses & spans), keeps hadRightContext=false unsettled, and chains Pass 1 -> Pass 2 in-flight', async () => {
    const reqNoRight = makeRequest([
      { id: 's0', raw: 'yige', text: '一个', alternatives: ['一个'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'zi', text: '字', alternatives: ['字', '资', '子'], uncertain: true, userLocked: false, lang: 'zh' },
    ], {
      spanCandidates: [
        {
          spanId: 'span:0..1',
          startSegIndex: 0,
          endSegIndex: 1,
          raw: 'yigezi',
          currentText: '一个字',
          alternatives: ['一个字', '一个资', '一个子'],
        },
      ],
    });

    const spanBlocked = parseOpenJevSpanResponse(
      {
        answers: {
          'span:0..1': {
            type: 'choice',
            answer: '一个资',
            confidence: 0.45,
            probabilities: { 一个字: 0.12, 一个资: 0.45 },
          },
        },
      },
      reqNoRight,
      0.55
    );
    expect(spanBlocked).toEqual([]);

    expect(
      isSettledAiSegment(
        { userLocked: false, aiPass2Verified: true, aiConfidence: 0.99, aiHadRightContext: false },
        0,
        3
      )
    ).toBe(false);

    // Pass 1 -> Pass 2 in-flight chaining in SemanticRescorer
    let calls = 0;
    globalThis.fetch = vi.fn(async (_url: string, init?: RequestInit) => {
      calls++;
      const body = JSON.parse(String(init?.body)) as { questions: Record<string, unknown> };
      if (calls === 1) {
        expect(Object.keys(body.questions)).toEqual(['span:1..3']);
        return {
          ok: true,
          json: async () => ({
            answers: {
              'span:1..3': { type: 'choice', answer: '点复制调试', confidence: 0.92 },
            },
          }),
        };
      }
      // Second call happens immediately in-flight inside runOpenJev over rewritten segments [seg-0..seg-3]
      expect(body.questions['seg-1']).toBeDefined();
      return {
        ok: true,
        json: async () => ({
          answers: {
            'seg-1': { type: 'choice', answer: '电', confidence: 0.91 },
            'seg-2': { type: 'choice', answer: '复制', confidence: 0.95 },
          },
        }),
      };
    }) as unknown as typeof fetch;

    const chainedReq = makeRequest(
      [
        { id: 'seg-0', raw: 'vijp', text: '直接', alternatives: ['直接'], uncertain: false, userLocked: false, lang: 'zh', aiPass2Verified: true, aiConfidence: 0.95, aiHadRightContext: true },
        { id: 'seg-1', raw: 'dmfu', text: '颠覆', alternatives: ['颠覆', '点服'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-2', raw: 'vitn', text: '纸条', alternatives: ['纸条'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 'seg-3', raw: 'ui', text: '是', alternatives: ['是', '时'], uncertain: true, userLocked: false, lang: 'zh' },
      ],
      {
        spanCandidates: [
          {
            spanId: 'span:1..3',
            startSegIndex: 1,
            endSegIndex: 3,
            raw: 'dmfuvitnui',
            currentText: '颠覆纸条是',
            alternatives: ['颠覆纸条是', '点复制调试'],
            alternativeSegments: {
              点复制调试: [
                { raw: 'dm', text: '点', alternatives: ['点', '电', '店'] },
                { raw: 'fuvi', text: '复制', alternatives: ['复制', '付之'] },
                { raw: 'tnui', text: '调试', alternatives: ['调试', '挑事'] },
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

    const rescorer = new SemanticRescorer();
    const chainedRes = await rescorer.rescore(chainedReq);
    expect(calls).toBe(2);
    expect(chainedRes.pass2Chained).toBe(true);
    expect(chainedRes.spanPatches?.map((s) => s.newText)).toEqual(['点复制调试']);
    expect(chainedRes.patches).toEqual([
      { segmentId: 'seg-1', newText: '电', reason: 'openjev-direct-readout', confidence: 0.91 },
    ]);
    expect(chainedRes.confirmations).toContainEqual({
      segmentId: 'seg-2',
      text: '复制',
      confidence: 0.95,
    });
  });
});

describe('English hotword stopword filtering, customEnMap isolation & casing gatekeeping', () => {
  it('excludes chat timestamps, weekdays, months, timezones, and common 2-letter stopwords from enMap while preserving customEnMap', () => {
    const doc = makeDoc(
      `<!doctype html>
      <html>
        <head><title>Team Chat - Mon Jan 12 PST</title></head>
        <body>
          <div class="msg"><span>11:19 AM</span> Hey, OK! Check ID 42 and CC Bob.</div>
          <div class="msg"><span>2:45 PM</span> Tue Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec EST EDT UTC GMT</div>
          <div class="msg"><span>3:00 PM</span> AN BE MY UP US WE HI OH AH RE</div>
          <div class="msg">Discussion about React, BUILD pipelines, and Build tools</div>
          <textarea id="composer"></textarea>
        </body>
      </html>`,
      'https://chat.example.com/room/42'
    );

    const bundle = extractWebpageContext(doc, doc.getElementById('composer'), [
      'VoidInput',
      'AM',
      'BUILD',
    ]);

    for (const stop of [
      'pm',
      'an',
      'be',
      'my',
      'up',
      'us',
      'we',
      'ok',
      'hi',
      'oh',
      'ah',
      'id',
      're',
      'cc',
      'pst',
      'pdt',
      'est',
      'edt',
      'utc',
      'gmt',
      'mon',
      'tue',
      'wed',
      'thu',
      'fri',
      'sat',
      'sun',
      'jan',
      'feb',
      'mar',
      'apr',
      'may',
      'jun',
      'jul',
      'aug',
      'sep',
      'oct',
      'nov',
      'dec',
    ]) {
      expect(bundle.enMap[stop]).toBeUndefined();
      expect(bundle.topHotwords).not.toContain(stop.toUpperCase());
    }

    // Without customHotwords, AM from "11:19 AM" must NOT be scraped at all.
    const scrapedOnly = extractWebpageContext(doc, doc.getElementById('composer'));
    expect(scrapedOnly.enMap.am).toBeUndefined();
    expect(scrapedOnly.topHotwords).not.toContain('AM');
    expect(scrapedOnly.enMap.react).toBe('React');

    // Explicit customHotwords preserve canonical casing in customEnMap & win over DOM mixed case ('Build')
    expect(bundle.customEnMap).toEqual({
      voidinput: 'VoidInput',
      am: 'AM',
      build: 'BUILD',
    });
    expect(bundle.enMap.am).toBe('AM');
    expect(bundle.enMap.build).toBe('BUILD');
    expect(bundle.enMap.voidinput).toBe('VoidInput');
  });

  it('never falsely flips English casing in heuristic fallback and routes casing slots cleanly through OpenJev Pass 2', () => {
    const heuristicReq = makeRequest(
      [
        {
          id: 'seg-0',
          raw: 'we',
          text: 'we',
          alternatives: ['we'],
          uncertain: false,
          userLocked: false,
          lang: 'en',
        },
        {
          id: 'seg-1',
          raw: 'should',
          text: 'should',
          alternatives: ['should'],
          uncertain: false,
          userLocked: false,
          lang: 'en',
        },
        {
          id: 'seg-2',
          raw: 'build',
          text: 'build',
          alternatives: ['build', 'BUILD'],
          uncertain: true,
          userLocked: false,
          lang: 'en',
        },
        {
          id: 'seg-3',
          raw: 'react',
          text: 'React',
          alternatives: ['React', 'react'],
          uncertain: true,
          userLocked: false,
          lang: 'en',
        },
      ],
      {
        pageSummary: 'BUILD React AM',
        hotwords: ['BUILD', 'React', 'AM'],
      }
    );
    expect(rescoreHeuristically(heuristicReq)).toEqual([]);

    // OpenJev Pass 2 sees ['build', 'BUILD'] and ['React', 'react'] cleanly and parses both patches & confirmations
    const openJevPayload = buildOpenJevRequest(heuristicReq, 'openjev-local', true);
    expect(openJevPayload).not.toBeNull();
    expect(openJevPayload!.questions['seg-2']?.options).toEqual(['build', 'BUILD']);
    expect(openJevPayload!.questions['seg-3']?.options).toEqual(['React', 'react']);

    const parsed = parseOpenJevResponseWithConfirmations(
      {
        answers: {
          'seg-2': { type: 'choice', answer: 'build', confidence: 0.91 },
          'seg-3': { type: 'choice', answer: 'react', confidence: 0.93 },
        },
      },
      heuristicReq,
      0.55
    );
    expect(parsed).not.toBeNull();
    expect(parsed!.confirmations).toEqual([
      { segmentId: 'seg-2', text: 'build', confidence: 0.91 },
    ]);
    expect(parsed!.patches).toEqual([
      { segmentId: 'seg-3', newText: 'react', reason: 'openjev-direct-readout', confidence: 0.93 },
    ]);
  });
});

describe('>=5-char ALL-CAPS stopword exclusion & silent casing-only EN ambiguity', () => {
  const originalFetch = globalThis.fetch;
  const originalLanguageModel = (globalThis as Record<string, unknown>).LanguageModel;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalLanguageModel === undefined) {
      delete (globalThis as Record<string, unknown>).LanguageModel;
    } else {
      (globalThis as Record<string, unknown>).LanguageModel = originalLanguageModel;
    }
    clearOpenJevHealthCache();
    clearOllamaHealthCache();
    vi.restoreAllMocks();
  });

  it('excludes >=5-char ALL-CAPS stopwords (ERROR, WARNING, UPDATE, etc.), ignores single stray prose UI/AI, and keeps repeated or strong-signal UI/AI/API/JSON/React', () => {
    const singleProseDoc = makeDoc(
      `<!doctype html>
      <html>
        <head><title>Dashboard</title></head>
        <body>
          <div class="msg">Switch UI or AI once in body prose</div>
          <textarea id="composer"></textarea>
        </body>
      </html>`,
      'https://app.example.com/chat'
    );
    const singleBundle = extractWebpageContext(singleProseDoc, singleProseDoc.getElementById('composer'));
    expect(singleBundle.enMap.ui).toBeUndefined();
    expect(singleBundle.enMap.ai).toBeUndefined();

    const doc = makeDoc(
      `<!doctype html>
      <html>
        <head><title>UPDATE WARNING ERROR Console</title></head>
        <body>
          <div class="msg">PLEASE SUBMIT DEFAULT OBJECT STRING RETURN CHECK DELETE CREATE</div>
          <div class="msg">UI AI API JSON React</div>
          <div class="msg">Discuss UI and AI architecture</div>
          <textarea id="composer"></textarea>
        </body>
      </html>`,
      'https://app.example.com/logs'
    );

    const bundle = extractWebpageContext(doc, doc.getElementById('composer'));
    for (const stop of [
      'error',
      'warning',
      'update',
      'please',
      'submit',
      'return',
      'default',
      'object',
      'string',
      'check',
      'delete',
      'create',
    ]) {
      expect(bundle.enMap[stop]).toBeUndefined();
      expect(bundle.topHotwords).not.toContain(stop.toUpperCase());
    }

    expect(bundle.enMap.ui).toBe('UI');
    expect(bundle.enMap.ai).toBe('AI');
    expect(bundle.enMap.api).toBe('API');
    expect(bundle.enMap.json).toBe('JSON');
    expect(bundle.enMap.react).toBe('React');
  });

  it('skips casing-only EN segments in non-OpenJev SLMs & prompt slots while keeping them in OpenJev Pass 2', async () => {
    const casingSeg: RescoreSegmentInput = {
      id: 'seg-1',
      raw: 'build',
      text: 'build',
      alternatives: ['build', 'Build'],
      uncertain: true,
      userLocked: false,
      lang: 'en',
    };
    const reactCasingSeg: RescoreSegmentInput = {
      id: 'seg-2',
      raw: 'react',
      text: 'React',
      alternatives: ['React', 'react'],
      uncertain: true,
      userLocked: false,
      lang: 'en',
    };
    const homographSeg: RescoreSegmentInput = {
      id: 'seg-3',
      raw: 'ui',
      text: '是',
      alternatives: ['是', 'UI'],
      uncertain: true,
      userLocked: false,
      lang: 'en',
    };

    expect(isCasingOnlyEnSegment(casingSeg)).toBe(true);
    expect(isCasingOnlyEnSegment(reactCasingSeg)).toBe(true);
    expect(isCasingOnlyEnSegment(homographSeg)).toBe(false);

    const casingOnlyReq = makeRequest([
      {
        id: 'seg-0',
        raw: 'we',
        text: 'we',
        alternatives: ['we'],
        uncertain: false,
        userLocked: false,
        lang: 'en',
      },
      casingSeg,
      reactCasingSeg,
    ]);

    expect(hasAmbiguousSegments(casingOnlyReq)).toBe(false);
    expect(getAmbiguousSegments(casingOnlyReq)).toEqual([]);

    // Mixed clause with real Chinese ambiguity + casing-only EN must omit [seg-1: build | Build] from generative SLM prompt
    const mixedPromptReq = makeRequest([
      {
        id: 'seg-0',
        raw: 'vege',
        text: '这个',
        alternatives: ['这个', '哲个'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
      casingSeg,
    ]);
    const prompt = buildRescorePrompt(mixedPromptReq);
    expect(prompt).toContain('[seg-0: 这个 | 哲个]');
    expect(prompt).not.toContain('[seg-1:');

    // Non-OpenJev generative SLMs (chrome-builtin / ollama) do NOT fire on casing-only EN
    const lmPromptMock = vi.fn(async () => '{"patches":[]}');
    (globalThis as Record<string, unknown>).LanguageModel = {
      availability: vi.fn(async () => 'available'),
      create: vi.fn(async () => ({ prompt: lmPromptMock })),
    };
    const fetchSpy = vi.fn();
    globalThis.fetch = fetchSpy as unknown as typeof fetch;

    const rescorer = new SemanticRescorer();
    const chromeRes = await rescorer.rescore({
      ...casingOnlyReq,
      settings: { ...casingOnlyReq.settings!, aiBackend: 'chrome-builtin' },
    });
    expect(chromeRes.backendUsed).toBe('heuristic');
    expect(chromeRes.patches).toEqual([]);
    expect(lmPromptMock).not.toHaveBeenCalled();

    const ollamaRes = await rescorer.rescore({
      ...casingOnlyReq,
      settings: { ...casingOnlyReq.settings!, aiBackend: 'ollama' },
    });
    expect(ollamaRes.backendUsed).toBe('heuristic');
    expect(ollamaRes.patches).toEqual([]);
    expect(fetchSpy).not.toHaveBeenCalled();

    // OpenJev Pass 2 STILL includes casing-only EN at priority 0 and evaluates it
    const openJevSlots = getOpenJevTargetSlots(casingOnlyReq, true);
    expect(openJevSlots.map((s) => s.seg.id)).toEqual(['seg-1', 'seg-2']);
    globalThis.fetch = vi.fn(async (url: string) => {
      if (url.endsWith('/v1/systemone')) {
        return {
          ok: true,
          json: async () => ({
            answers: {
              'seg-1': { type: 'choice', answer: 'Build', confidence: 0.92 },
              'seg-2': { type: 'choice', answer: 'react', confidence: 0.94 },
            },
          }),
        };
      }
      throw new Error(`unexpected fetch: ${url}`);
    }) as unknown as typeof fetch;

    const openJevRes = await rescorer.rescore({
      ...casingOnlyReq,
      settings: {
        ...casingOnlyReq.settings!,
        aiBackend: 'openjev',
        openjevUrl: 'http://127.0.0.1:8765',
        openjevModel: 'openjev-local',
      },
    });
    expect(openJevRes.backendUsed).toBe('openjev');
    expect(openJevRes.patches).toEqual([
      { segmentId: 'seg-1', newText: 'Build', reason: 'openjev-direct-readout', confidence: 0.92 },
      { segmentId: 'seg-2', newText: 'react', reason: 'openjev-direct-readout', confidence: 0.94 },
    ]);
  });

  it('caps OpenJev options at 12 and slots at 16, relaxes 0.72 wall safely, and avoids offline cooldown on aborted requests', async () => {
    clearInFlightRescores();
    clearOpenJevHealthCache();
    swRescorer.resetNegativeCache();

    // 1. 16 options per slot & 16 slots on an 18-segment Chinese sentence
    const manyAlts = [
      '子', '自', '资', '滋', '仔', '紫', '姿', '姊', '咨', '孜', '字', '兹',
      '崽', '淄', '梓', '滓', '耔', '茈',
    ];
    const longSegments: RescoreSegmentInput[] = Array.from({ length: 18 }, (_, i) => ({
      id: `seg-${i}`,
      raw: 'zi',
      text: '子',
      alternatives: i === 0 ? manyAlts : ['子', '字', '自', '资'],
      uncertain: i < 16,
      userLocked: false,
      lang: 'zh',
    }));
    const longReq = makeRequest(longSegments, {
      settings: { ...makeRequest([]).settings!, aiBackend: 'openjev', openjevUrl: 'http://127.0.0.1:8765' },
    });
    const longPayload = buildOpenJevRequest(longReq, 'openjev-local', true);
    expect(longPayload).not.toBeNull();
    expect(Object.keys(longPayload!.questions).length).toBe(16);
    expect(longPayload!.questions['seg-0'].options.length).toBe(16);
    expect(longPayload!.questions['seg-0'].options).toContain('字');

    // 2. Relaxed hasRightContext === false threshold: accepts 0.6619 vs 0.0027 (and >= 0.50 * 2.5x or >= 0.62)
    // while still blocking weak < 0.50 (0.46) or close non-dominant (0.56 vs 0.44) flips.
    const noRightReq = makeRequest([
      {
        id: 's0',
        raw: 'zi',
        text: '资',
        alternatives: ['资', '字', '自', '子'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      },
    ]);
    expect(
      parseOpenJevResponse(
        {
          answers: {
            s0: { type: 'choice', answer: '字', confidence: 0.6619, probabilities: { 资: 0.0027, 字: 0.6619 } },
          },
        },
        noRightReq,
        0.55
      )
    ).toEqual([
      {
        segmentId: 's0',
        newText: '字',
        reason: 'openjev-direct-readout',
        confidence: 0.662,
        probabilities: { 字: 0.6619, 资: 0.0027 },
      },
    ]);

    expect(
      parseOpenJevResponse(
        {
          answers: {
            s0: { type: 'choice', answer: '字', confidence: 0.52, probabilities: { 资: 0.15, 字: 0.52 } },
          },
        },
        noRightReq,
        0.55
      )
    ).toEqual([
      {
        segmentId: 's0',
        newText: '字',
        reason: 'openjev-direct-readout',
        confidence: 0.52,
        probabilities: { 字: 0.52, 资: 0.15 },
      },
    ]);

    expect(
      parseOpenJevResponse(
        {
          answers: {
            s0: { type: 'choice', answer: '字', confidence: 0.56, probabilities: { 资: 0.44, 字: 0.56 } },
          },
        },
        noRightReq,
        0.55
      )
    ).toEqual([]);

    // Pass 1 span relaxation without right context (e.g. "一个汉子" -> "一个汉字" at 0.64)
    const noRightSpanReq = makeRequest(
      [
        { id: 's0', raw: 'yige', text: '一个', alternatives: ['一个'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 's1', raw: 'hjzi', text: '汉子', alternatives: ['汉子', '汉字'], uncertain: true, userLocked: false, lang: 'zh' },
      ],
      {
        spanCandidates: [
          {
            spanId: 'span:0..1',
            startSegIndex: 0,
            endSegIndex: 1,
            raw: 'yigehjzi',
            currentText: '一个汉子',
            alternatives: ['一个汉子', '一个汉字'],
          },
        ],
      }
    );
    expect(
      parseOpenJevSpanResponse(
        {
          answers: {
            'span:0..1': {
              type: 'choice',
              answer: '一个汉字',
              confidence: 0.64,
              probabilities: { 一个汉子: 0.18, 一个汉字: 0.64 },
            },
          },
        },
        noRightSpanReq,
        0.55
      )
    ).toEqual([
      {
        spanId: 'span:0..1',
        startSegIndex: 0,
        endSegIndex: 1,
        newText: '一个汉字',
        newSegments: undefined,
        reason: 'openjev-nbest-lattice',
        confidence: 0.64,
        probabilities: { 一个汉字: 0.64, 一个汉子: 0.18 },
      },
    ]);

    // 3. Aborted superseded requests in rescorer & service-worker do NOT mark OpenJev offline
    //    and isolate coalescing per (tabId, clauseId) without aborting other clauses.
    let callIdx = 0;
    const abortedSignals: boolean[] = [];
    globalThis.fetch = vi.fn((_url: string, init?: RequestInit) => {
      const idx = ++callIdx;
      const sig = init?.signal;
      return new Promise((resolve, reject) => {
        if (idx === 1) {
          sig?.addEventListener('abort', () => {
            abortedSignals.push(true);
            reject(new DOMException('Aborted', 'AbortError'));
          });
        } else {
          resolve({
            ok: true,
            json: async () => ({
              answers: {
                s0: { type: 'choice', answer: '字', confidence: 0.91, probabilities: { 资: 0.05, 字: 0.91 } },
              },
            }),
          });
        }
      });
    }) as unknown as typeof fetch;

    const reqA1 = makeRequest(noRightReq.segments, {
      requestId: 'a1',
      clauseId: 'clause-A',
      settings: { ...noRightReq.settings!, aiBackend: 'auto', openjevUrl: 'http://127.0.0.1:8765' },
    });
    const reqA2 = makeRequest(noRightReq.segments, {
      requestId: 'a2',
      clauseId: 'clause-A',
      settings: { ...noRightReq.settings!, aiBackend: 'auto', openjevUrl: 'http://127.0.0.1:8765' },
    });
    const reqB1 = makeRequest(noRightReq.segments, {
      requestId: 'b1',
      clauseId: 'clause-B',
      settings: { ...noRightReq.settings!, aiBackend: 'auto', openjevUrl: 'http://127.0.0.1:8765' },
    });

    const pA1 = handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: reqA1 }, { tab: { id: 7 } } as chrome.runtime.MessageSender);
    const pB1 = handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: reqB1 }, { tab: { id: 7 } } as chrome.runtime.MessageSender);
    // Supersede only (tab 7, clause-A) — must NOT abort clause-B!
    const pA2 = handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: reqA2 }, { tab: { id: 7 } } as chrome.runtime.MessageSender);

    const [rA1, rB1, rA2] = (await Promise.all([pA1, pB1, pA2])) as Array<RescoreResponse | null>;
    expect(abortedSignals.length).toBe(1);
    expect(rA1?.aborted).toBe(true);
    expect(rB1?.backendUsed).toBe('openjev');
    expect(rB1?.aborted).toBeUndefined();
    expect(rA2?.backendUsed).toBe('openjev');
    expect(rA2?.aborted).toBeUndefined();

    // Separate frameIds in the same tab using identical clauseId ("clause_1") must NOT abort each other!
    let frameReqCount = 0;
    const frameAborted: boolean[] = [];
    globalThis.fetch = vi.fn((_url: string, init?: RequestInit) => {
      frameReqCount++;
      const sig = init?.signal;
      return new Promise((resolve, reject) => {
        sig?.addEventListener('abort', () => {
          frameAborted.push(true);
          reject(new DOMException('Aborted', 'AbortError'));
        });
        setTimeout(() => {
          resolve({
            ok: true,
            json: async () => ({
              answers: {
                s0: { type: 'choice', answer: '字', confidence: 0.91, probabilities: { 资: 0.05, 字: 0.91 } },
              },
            }),
          });
        }, 5);
      });
    }) as unknown as typeof fetch;

    const reqF0 = makeRequest(noRightReq.segments, {
      requestId: 'f0',
      clauseId: 'clause_1',
      settings: { ...noRightReq.settings!, aiBackend: 'auto', openjevUrl: 'http://127.0.0.1:8765' },
    });
    const reqF2 = makeRequest(noRightReq.segments, {
      requestId: 'f2',
      clauseId: 'clause_1',
      settings: { ...noRightReq.settings!, aiBackend: 'auto', openjevUrl: 'http://127.0.0.1:8765' },
    });
    const [resF0, resF2] = (await Promise.all([
      handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: reqF0 }, { tab: { id: 7 }, frameId: 0 } as chrome.runtime.MessageSender),
      handleRuntimeMessage({ type: 'RESCORE_CLAUSE', payload: reqF2 }, { tab: { id: 7 }, frameId: 2 } as chrome.runtime.MessageSender),
    ])) as Array<RescoreResponse | null>;
    expect(frameReqCount).toBe(2);
    expect(frameAborted).toEqual([]);
    expect(resF0?.aborted).toBeUndefined();
    expect(resF2?.aborted).toBeUndefined();
    expect(resF0?.backendUsed).toBe('openjev');
    expect(resF2?.backendUsed).toBe('openjev');
  });

  it('Fix F & Fix A: protects verified dictionary phrases from non-dict compositional flips (<0.95) and splits non-dict 4-key span items', async () => {
    const dictReq = makeRequest([
      {
        id: 's0',
        raw: 'hzxr',
        text: '候选',
        alternatives: ['候选', '侯选', '后选'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
        isDictPhrase: true,
        dictPhrases: ['候选'],
      },
      {
        id: 's1',
        raw: 'hjzi',
        text: '汉子',
        alternatives: ['汉子', '汉字'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
        isDictPhrase: true,
        dictPhrases: ['汉子', '汉字'],
      },
    ]);

    // 0.882 flip to non-dictionary compositional "侯选" is blocked; verified dict flip "汉字" at 0.78 is accepted
    const parsedBlocked = parseOpenJevResponse(
      {
        answers: {
          s0: { type: 'choice', answer: '侯选', confidence: 0.882, probabilities: { 候选: 0.118, 侯选: 0.882 } },
          s1: { type: 'choice', answer: '汉字', confidence: 0.78, probabilities: { 汉子: 0.22, 汉字: 0.78 } },
        },
      },
      dictReq,
      0.55
    );
    expect(parsedBlocked).toEqual([
      {
        segmentId: 's1',
        newText: '汉字',
        reason: 'openjev-direct-readout',
        confidence: 0.78,
        probabilities: { 汉字: 0.78, 汉子: 0.22 },
      },
    ]);

    // High confidence (>= 0.95) still allows override
    const parsedOverride = parseOpenJevResponse(
      {
        answers: {
          s0: { type: 'choice', answer: '后选', confidence: 0.96, probabilities: { 候选: 0.04, 后选: 0.96 } },
        },
      },
      dictReq,
      0.55
    );
    expect(parsedOverride).toHaveLength(1);
    expect(parsedOverride![0].newText).toBe('后选');

    // applySpanPatchesToRequest splits non-dict 4-key item (isDictPhrase: false) into two 1-char segments
    const spanReq = makeRequest([
      { id: 'seg-0', raw: 'ih', text: '常', alternatives: ['常', '长'], uncertain: true, userLocked: false, lang: 'zh' },
      { id: 'seg-1', raw: 'ju', text: '居', alternatives: ['居', '句'], uncertain: true, userLocked: false, lang: 'zh' },
    ]);
    const applied = applySpanPatchesToRequest(spanReq, [
      {
        spanId: 'span:0..1',
        startSegIndex: 0,
        endSegIndex: 1,
        newText: '长据',
        newSegments: [{ raw: 'ihju', text: '长据', isDictPhrase: false }],
        confidence: 0.9,
      },
    ]);
    expect(applied).not.toBeNull();
    expect(applied!.hasUnenrichedReplacement).toBe(true);
    expect(applied!.nextReq.segments.map((s) => `${s.raw}:${s.text}`)).toEqual(['ih:长', 'ju:据']);

    // When SemanticRescorer runs Pass 1 producing unenriched split replacements, pass2Chained MUST be false
    // so controller hydrates single-char options before running Pass 2.
    let splitCalls = 0;
    globalThis.fetch = vi.fn(async () => {
      splitCalls++;
      return {
        ok: true,
        json: async () => ({
          answers: {
            'span:0..1': { type: 'choice', answer: '长据', confidence: 0.91 },
          },
        }),
      };
    }) as unknown as typeof fetch;

    const splitRescoreReq = makeRequest(
      [
        { id: 'seg-0', raw: 'ih', text: '常', alternatives: ['常', '长'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-1', raw: 'ju', text: '居', alternatives: ['居', '句'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-2', raw: 'de', text: '的', alternatives: ['的', '地'], uncertain: true, userLocked: false, lang: 'zh' },
      ],
      {
        spanCandidates: [
          {
            spanId: 'span:0..1',
            startSegIndex: 0,
            endSegIndex: 1,
            raw: 'ihju',
            currentText: '常居',
            alternatives: ['常居', '长据'],
            alternativeSegments: {
              长据: [{ raw: 'ihju', text: '长据', isDictPhrase: false }],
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
    const splitRescorer = new SemanticRescorer();
    const splitRes = await splitRescorer.rescore(splitRescoreReq);
    expect(splitCalls).toBe(1);
    expect(splitRes.spanPatches?.map((s) => s.newText)).toEqual(['长据']);
    expect(splitRes.pass2Chained).toBe(false);

    // Fix C: Pure-lowercase non-dict complete-Xiaohe tokens (antvge) are excluded when base english lexicon is provided
    const xhDoc = makeDoc(
      `<html><body><code>antvge</code> <code>bash</code> <code>vitest</code> <code>OpenJev</code><textarea id="ed"></textarea></body></html>`,
      'https://github.com/org/repo'
    );
    const xhBundle = extractWebpageContext(xhDoc, xhDoc.getElementById('ed'), [], {
      bash: ['bash', 10],
    });
    expect(xhBundle.enMap.antvge).toBeUndefined();
    expect(xhBundle.enMap.bash).toBe('bash');
    expect(xhBundle.enMap.vitest).toBe('vitest');
    expect(xhBundle.enMap.openjev).toBe('OpenJev');

    // Fix F Pass-1 guard: reject borderline (<0.80) Pass-1 splits breaking a verified dictionary phrase into non-dict 1+1
    const spanGuardReq = makeRequest([
      {
        id: 's0',
        raw: 'hzxr',
        text: '候选',
        alternatives: ['候选', '后选', '后旋'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
        isDictPhrase: true,
        dictPhrases: ['候选'],
      },
    ]);
    spanGuardReq.spanCandidates = [
      {
        spanId: 'span:0..0',
        startSegIndex: 0,
        endSegIndex: 0,
        raw: 'hzxr',
        currentText: '候选',
        alternatives: ['候选', '后旋'],
        alternativeSegments: {
          候选: [{ raw: 'hzxr', text: '候选', isDictPhrase: true, dictPhrases: ['候选'] }],
          后旋: [
            { raw: 'hz', text: '后' },
            { raw: 'xr', text: '旋' },
          ],
        },
      },
    ];
    expect(
      parseOpenJevSpanResponse(
        {
          answers: {
            'span:0..0': {
              type: 'choice',
              answer: '后旋',
              confidence: 0.583,
              probabilities: { 候选: 0.417, 后旋: 0.583 },
            },
          },
        },
        spanGuardReq,
        0.55
      )
    ).toEqual([]);
    expect(
      parseOpenJevSpanResponse(
        {
          answers: {
            'span:0..0': {
              type: 'choice',
              answer: '后旋',
              confidence: 0.88,
              probabilities: { 候选: 0.12, 后旋: 0.88 },
            },
          },
        },
        spanGuardReq,
        0.55
      )
    ).toHaveLength(1);
  });

  it('treats server-side HTTP 499 as { aborted: true } without blacklisting OpenJev', async () => {
    clearOpenJevHealthCache();
    let calls = 0;
    globalThis.fetch = vi.fn(async () => {
      calls++;
      if (calls === 1) {
        return {
          ok: false,
          status: 499,
          json: async () => ({ cancelled: true }),
        };
      }
      return {
        ok: true,
        status: 200,
        json: async () => ({
          answers: {
            s0: { type: 'choice', answer: '直出', confidence: 0.91, probabilities: { 指出: 0.09, 直出: 0.91 } },
          },
        }),
      };
    }) as unknown as typeof fetch;

    const ctrl = new AbortController();
    const req = makeRequest(
      [
        {
          id: 's0',
          raw: 'viiu',
          text: '指出',
          alternatives: ['指出', '直出'],
          uncertain: true,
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

    const rescorer = new SemanticRescorer();
    const first = await rescorer.rescore(req, ctrl.signal);
    expect(ctrl.signal.aborted).toBe(false);
    expect(first.backendUsed).toBe('openjev');
    expect(first.aborted).toBe(true);
    expect(first.patches).toEqual([]);

    // Immediate follow-up in 'auto' mode still hits OpenJev (not blacklisted) and succeeds
    const second = await rescorer.rescore(req);
    expect(calls).toBe(2);
    expect(second.backendUsed).toBe('openjev');
    expect(second.aborted).toBeUndefined();
    expect(second.patches).toEqual([
      {
        segmentId: 's0',
        newText: '直出',
        reason: 'openjev-direct-readout',
        confidence: 0.91,
        probabilities: { 直出: 0.91, 指出: 0.09 },
      },
    ]);
  });

  it('targets uncertain punct in OpenJev without spurious spaces and enforces >= 0.90 anti-drift guard when unanchored', () => {
    // Uncertain '.' after filename prefix or at Chinese sentence end participates in OpenJev
    const reqNoRight = makeRequest(
      [
        {
          id: 's0',
          raw: 'UI',
          text: 'UI',
          alternatives: ['UI'],
          uncertain: false,
          userLocked: false,
          lang: 'en',
          spaceBefore: false,
        },
        {
          id: 's1',
          raw: '.',
          text: '。',
          alternatives: ['。', '.'],
          uncertain: true,
          userLocked: false,
          lang: 'punct',
          spaceBefore: false,
        },
      ],
      { leftContext: '是打成了 ' }
    );

    const slots = getOpenJevTargetSlots(reqNoRight, true);
    expect(slots.map((s) => s.seg.id)).toEqual(['s1']);

    const ojNoRight = buildOpenJevRequest(reqNoRight, 'openjev-local', true)!;
    // CRITICAL: prefix before punct must NOT inject a space after ASCII 'UI'!
    expect(ojNoRight.questions.s1.prefix).toBe('是打成了 UI');
    expect(ojNoRight.questions.s1.suffix).toBe('');
    expect(ojNoRight.questions.s1.options).toEqual(['。', '.']);

    // Without right context, confidence 0.85 (< 0.90) MUST NOT drift '。' -> '.'
    expect(
      parseOpenJevResponse(
        {
          answers: {
            s1: { type: 'choice', answer: '.', confidence: 0.85, probabilities: { '。': 0.15, '.': 0.85 } },
          },
        },
        reqNoRight,
        0.55
      )
    ).toEqual([]);

    // Strong >= 0.90 overrides even without right context
    expect(
      parseOpenJevResponse(
        {
          answers: {
            s1: { type: 'choice', answer: '.', confidence: 0.93, probabilities: { '。': 0.07, '.': 0.93 } },
          },
        },
        reqNoRight,
        0.55
      )
    ).toEqual([
      {
        segmentId: 's1',
        newText: '.',
        reason: 'openjev-direct-readout',
        confidence: 0.93,
        probabilities: { '.': 0.93, '。': 0.07 },
      },
    ]);

    // When trailingContext supplies right text, leading space is preserved and standard confidence threshold applies
    const reqWithRight = makeRequest(
      reqNoRight.segments,
      { leftContext: '检查 decoder', trailingContext: ' And run tests' }
    );
    const ojWithRight = buildOpenJevRequest(reqWithRight, 'openjev-local', true)!;
    expect(ojWithRight.questions.s1.suffix).toBe(' And run tests');
    expect(
      parseOpenJevResponse(
        {
          answers: {
            s1: { type: 'choice', answer: '.', confidence: 0.72, probabilities: { '。': 0.28, '.': 0.72 } },
          },
        },
        reqWithRight,
        0.55
      )
    ).toEqual([
      {
        segmentId: 's1',
        newText: '.',
        reason: 'openjev-direct-readout',
        confidence: 0.72,
        probabilities: { '.': 0.72, '。': 0.28 },
      },
    ]);

    // Heuristic rescorer resolves uncertain punct cleanly with trailingContext and code-shaped tokens
    const heuristicZh = rescoreHeuristically(
      makeRequest(
        [
          { id: 's0', raw: 'UI', text: 'UI', alternatives: ['UI'], uncertain: false, userLocked: false, lang: 'en' },
          { id: 's1', raw: '.', text: '.', alternatives: ['.', '。'], uncertain: true, userLocked: false, lang: 'punct' },
        ],
        { leftContext: '是打成了 ', trailingContext: '同时看看效果' }
      )
    );
    expect(heuristicZh).toEqual([
      { segmentId: 's1', newText: '。', reason: 'heuristic-context' },
    ]);
  });

  it('v0.3.9 Finding 3: upgrades code-shaped punct on spaced CJK trailingContext while keeping glued/ASCII right half-width and retries OpenJev punct slots when meaningful right context arrives', () => {
    // 1. Heuristic rescorer: spaced CJK right (' 像现在') upgrades my_var. -> 。,
    //    while glued CJK (strongRelativeWin.想你之前), empty right, and spaced ASCII (' foo') stay '.'
    const makeMyVarReq = (trailingContext?: string) =>
      makeRequest(
        [
          { id: 's0', raw: 'var', text: 'var', alternatives: ['var'], uncertain: false, userLocked: false, lang: 'en' },
          { id: 's1', raw: '.', text: '.', alternatives: ['.', '。'], uncertain: true, userLocked: false, lang: 'punct' },
        ],
        { leftContext: '比如问一下 my_', ...(trailingContext !== undefined ? { trailingContext } : {}) }
      );
    expect(rescoreHeuristically(makeMyVarReq(' 像现在'))).toEqual([
      { segmentId: 's1', newText: '。', reason: 'heuristic-context' },
    ]);
    expect(rescoreHeuristically(makeMyVarReq(''))).toEqual([]);
    expect(rescoreHeuristically(makeMyVarReq(' foo'))).toEqual([]);
    expect(
      rescoreHeuristically(
        makeRequest(
          [
            { id: 's0', raw: 'strongRelativeWin', text: 'strongRelativeWin', alternatives: ['strongRelativeWin'], uncertain: false, userLocked: false, lang: 'en' },
            { id: 's1', raw: '.', text: '.', alternatives: ['.', '。'], uncertain: true, userLocked: false, lang: 'punct' },
          ],
          { leftContext: '关掉 ', trailingContext: '想你之前' }
        )
      )
    ).toEqual([]);

    // 2. getOpenJevTargetSlots: unlocked punct with !aiHadRightContext is eligible once trailingContext
    //    supplies >= 1 CJK char or >= 2 non-punct chars (even if uncertain was cleared), NOT on single 'T'
    const settledNoRightPunct: RescoreSegmentInput = {
      id: 's1',
      raw: '.',
      text: '.',
      alternatives: ['.', '。'],
      uncertain: false,
      userLocked: false,
      lang: 'punct',
      aiResolved: true,
      aiPass2Verified: true,
      aiConfidence: 0.85,
      aiHadRightContext: false,
      aiRightContextLen: 0,
    };
    const baseSegs: RescoreSegmentInput[] = [
      { id: 's0', raw: 'var', text: 'var', alternatives: ['var'], uncertain: false, userLocked: false, lang: 'en', aiPass2Verified: true, aiConfidence: 0.99, aiHadRightContext: true },
      settledNoRightPunct,
    ];
    expect(getOpenJevTargetSlots(makeRequest(baseSegs, { leftContext: '比如问一下 my_', trailingContext: ' T' }), true)).toEqual([]);
    expect(
      getOpenJevTargetSlots(makeRequest(baseSegs, { leftContext: '比如问一下 my_', trailingContext: ' 像现在' }), true).map(
        (s) => s.seg.id
      )
    ).toEqual(['s1']);
    expect(
      getOpenJevTargetSlots(makeRequest(baseSegs, { leftContext: '比如问一下 my_', trailingContext: ' This' }), true).map(
        (s) => s.seg.id
      )
    ).toEqual(['s1']);

    // 3. R2 Fix 1: Certain punct with aiResolved: undefined & aiHadRightContext: undefined
    //    must NOT be retried by OpenJev or heuristic rescorer even with trailingContext
    const certainNonAiPunct: RescoreSegmentInput[] = [
      { id: 's0', raw: 'womfzjkj', text: '我们在看', alternatives: ['我们在看'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: '.', text: '.', alternatives: ['.', '。'], uncertain: false, userLocked: false, lang: 'punct' },
    ];
    expect(
      getOpenJevTargetSlots(makeRequest(certainNonAiPunct, { trailingContext: ' Hello' }), true)
    ).toEqual([]);
    expect(
      rescoreHeuristically(makeRequest(certainNonAiPunct, { trailingContext: ' Hello' }))
    ).toEqual([]);

    // 4. R2 Fix 3: rescoreUncertainPunctCandidate preserves spaceBefore so '比如 use React。'
    //    is not misclassified as camelCase 'useReact'
    const spacedEnPunct: RescoreSegmentInput[] = [
      { id: 's0', raw: 'biru', text: '比如', alternatives: ['比如'], uncertain: false, userLocked: false, lang: 'zh' },
      { id: 's1', raw: 'use', text: 'use', alternatives: ['use'], uncertain: false, userLocked: false, lang: 'en', spaceBefore: true },
      { id: 's2', raw: 'React', text: 'React', alternatives: ['React'], uncertain: false, userLocked: false, lang: 'en', spaceBefore: true },
      { id: 's3', raw: '.', text: '.', alternatives: ['.', '。'], uncertain: true, userLocked: false, lang: 'punct' },
    ];
    expect(rescoreHeuristically(makeRequest(spacedEnPunct))).toEqual([
      { segmentId: 's3', newText: '。', reason: 'heuristic-context' },
    ]);
  });

  describe('v0.6.0 GEN-301 OpenJev Gates, Heuristic UI Guard & Coalescing Queue', () => {
    it('blocks premature 是->UI flips without right context, strips lowercase ui escape hatch, and guards 时(0.92)->是(0.51) & 断点->断开时', () => {
      const segShi: RescoreSegmentInput = {
        id: 's0',
        raw: 'ui',
        text: '是',
        alternatives: ['是', '时', 'UI', 'ui'],
        uncertain: true,
        userLocked: false,
        lang: 'zh',
      };
      // Without right context: 0.78 and strongRelativeWin (< 0.88) are rejected
      expect(
        parseOpenJevResponse(
          { answers: { s0: { answer: 'UI', confidence: 0.78, probabilities: { 是: 0.12, UI: 0.78 } } } },
          makeRequest([segShi], { leftContext: '因为换成' }),
          0.55
        )
      ).toEqual([]);
      // With right context or strong >= 0.90: allowed
      expect(
        parseOpenJevResponse(
          { answers: { s0: { answer: 'UI', confidence: 0.78, probabilities: { 是: 0.12, UI: 0.78 } } } },
          makeRequest([segShi], { leftContext: '这个', trailingContext: ' 设计很好看' }),
          0.55
        )
      ).toHaveLength(1);

      // cleanOptionsForSlot strips lowercase 'ui' alongside 'UI'/'是' for both lang='en' and lang='zh'
      expect(
        cleanOptionsForSlot(
          {
            id: 's0',
            raw: 'ui',
            text: 'UI',
            alternatives: ['UI', '是', 'ui'],
            uncertain: true,
            userLocked: false,
            lang: 'en',
          },
          'xiaohe'
        )
      ).toEqual(['UI', '是']);

      // Bypass hysteresis does NOT allow zh->zh 0.51 flip over 0.92 verified '时'
      const verifiedShi: RescoreSegmentInput = {
        id: 's1',
        raw: 'ui',
        text: '时',
        alternatives: ['时', '是', 'UI'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        aiPass2Verified: true,
        aiConfidence: 0.92,
        aiHadRightContext: false,
        aiRightContextLen: 0,
      };
      expect(
        parseOpenJevResponse(
          { answers: { s1: { answer: '是', confidence: 0.51, probabilities: { 时: 0.48, 是: 0.51 } } } },
          makeRequest([verifiedShi], { trailingContext: ' server 就能知道' }),
          0.55
        )
      ).toEqual([]);

      // Confident verified dict phrase '实现' resists borderline 0.66 flip to '视线'
      const verifiedImpl: RescoreSegmentInput = {
        id: 's0',
        raw: 'uixm',
        text: '实现',
        alternatives: ['实现', '事先', '视线'],
        uncertain: false,
        userLocked: false,
        lang: 'zh',
        isDictPhrase: true,
        dictPhrases: ['实现', '事先', '视线'],
      };
      expect(
        parseOpenJevResponse(
          { answers: { s0: { answer: '视线', confidence: 0.66, probabilities: { 实现: 0.25, 视线: 0.66 } } } },
          makeRequest([verifiedImpl], { trailingContext: ' fix。' }),
          0.55
        )
      ).toEqual([]);

      // Pass-1 overlapping dict-phrase reseg (断 | 开始 -> 断开 | 时 at 0.70) & uncertain multi-seg split (我 | 现象 | 知道 -> 我 | 先 | 想 | 知道 at 0.73)
      const overlapReq = makeRequest([
        { id: 'seg-0', raw: 'uds', text: 'uds', alternatives: ['uds'], uncertain: false, userLocked: false, lang: 'en' },
        { id: 'seg-1', raw: 'dr', text: '断', alternatives: ['断', '段'], uncertain: true, userLocked: false, lang: 'zh' },
        { id: 'seg-2', raw: 'kdui', text: '开始', alternatives: ['开始', '开时'], uncertain: false, userLocked: false, lang: 'zh', isDictPhrase: true, dictPhrases: ['开始'] },
      ]);
      overlapReq.spanCandidates = [
        {
          spanId: 'span:1..2',
          startSegIndex: 1,
          endSegIndex: 2,
          raw: 'drkdui',
          currentText: '断开始',
          alternatives: ['断开始', '断开时'],
          alternativeSegments: {
            断开始: [
              { raw: 'dr', text: '断' },
              { raw: 'kdui', text: '开始', isDictPhrase: true, dictPhrases: ['开始'] },
            ],
            断开时: [
              { raw: 'drkd', text: '断开', isDictPhrase: true, dictPhrases: ['断开'] },
              { raw: 'ui', text: '时' },
            ],
          },
        },
      ];
      expect(
        parseOpenJevSpanResponse(
          { answers: { 'span:1..2': { answer: '断开时', confidence: 0.70, probabilities: { 断开始: 0.25, 断开时: 0.70 } } } },
          overlapReq,
          0.55
        )
      ).toHaveLength(1);

      const multiUncReq = makeRequest([
        { id: 'seg-0', raw: 'wo', text: '我', alternatives: ['我'], uncertain: false, userLocked: false, lang: 'zh' },
        { id: 'seg-1', raw: 'xmxl', text: '现象', alternatives: ['现象', '先想'], uncertain: true, userLocked: false, lang: 'zh', isDictPhrase: true, dictPhrases: ['现象'] },
        { id: 'seg-2', raw: 'vidc', text: '知道', alternatives: ['知道'], uncertain: false, userLocked: false, lang: 'zh', isDictPhrase: true, dictPhrases: ['知道'] },
      ]);
      multiUncReq.spanCandidates = [
        {
          spanId: 'span:0..2',
          startSegIndex: 0,
          endSegIndex: 2,
          raw: 'woxmxlvidc',
          currentText: '我现象知道',
          alternatives: ['我现象知道', '我先想知道'],
          alternativeSegments: {
            我现象知道: [
              { raw: 'wo', text: '我' },
              { raw: 'xmxl', text: '现象', isDictPhrase: true, dictPhrases: ['现象'] },
              { raw: 'vidc', text: '知道', isDictPhrase: true, dictPhrases: ['知道'] },
            ],
            我先想知道: [
              { raw: 'wo', text: '我' },
              { raw: 'xm', text: '先' },
              { raw: 'xl', text: '想' },
              { raw: 'vidc', text: '知道', isDictPhrase: true, dictPhrases: ['知道'] },
            ],
          },
        },
      ];
      expect(
        parseOpenJevSpanResponse(
          { answers: { 'span:0..2': { answer: '我先想知道', confidence: 0.73, probabilities: { 我现象知道: 0.20, 我先想知道: 0.73 } } } },
          multiUncReq,
          0.55
        )
      ).toHaveLength(1);
    });

    it('heuristic rescorer does not flip glued unspaced 断开时 server or 因为换成是 to ui/UI', () => {
      const gluedShiReq = makeRequest([
        { id: 's0', raw: 'uds', text: 'uds', alternatives: ['uds'], uncertain: false, userLocked: false, lang: 'en' },
        { id: 's1', raw: 'drkd', text: '断开', alternatives: ['断开'], uncertain: false, userLocked: false, lang: 'zh', spaceBefore: true },
        { id: 's2', raw: 'ui', text: '时', alternatives: ['时', '是', 'ui'], uncertain: true, userLocked: false, lang: 'zh', spaceBefore: false },
        { id: 's3', raw: 'server', text: 'server', alternatives: ['server'], uncertain: false, userLocked: false, lang: 'en', spaceBefore: true },
      ]);
      expect(rescoreHeuristically(gluedShiReq)).toEqual([]);

      const huanChengReq = makeRequest(
        [
          { id: 's0', raw: 'ybww', text: '因为', alternatives: ['因为'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's1', raw: 'hrig', text: '换成', alternatives: ['换成'], uncertain: false, userLocked: false, lang: 'zh' },
          { id: 's2', raw: 'ui', text: '是', alternatives: ['是', '时', 'UI', 'ui'], uncertain: true, userLocked: false, lang: 'zh' },
        ],
        { pageSummary: 'We checked UI metrics once.' }
      );
      expect(rescoreHeuristically(huanChengReq)).toEqual([]);
    });

    it('SemanticRescorer serializes & coalesces queued OpenJev jobs by queueKey and avoids 5s cooldown on 1-2 timeouts (only >=3 or 5xx/network)', async () => {
      clearOpenJevHealthCache();
      let inFlight = 0;
      let maxInFlight = 0;
      const seenStates: string[] = [];
      const blockers: Array<() => void> = [];

      globalThis.fetch = vi.fn(async (_url, init) => {
        inFlight++;
        maxInFlight = Math.max(maxInFlight, inFlight);
        const parsed = JSON.parse(String(init?.body ?? '{}'));
        seenStates.push(String(parsed.state ?? ''));
        await new Promise<void>((resolve) => {
          blockers.push(resolve);
        });
        inFlight--;
        return {
          ok: true,
          status: 200,
          json: async () => ({
            answers: { s0: { type: 'choice', answer: '直出', confidence: 0.91, probabilities: { 指出: 0.09, 直出: 0.91 } } },
          }),
        } as unknown as Response;
      }) as unknown as typeof fetch;

      const rescorer = new SemanticRescorer({ openjevTimeoutMs: 5000, openjevCooldownMs: 5000 });
      const mk = (id: string, leftContext: string) =>
        makeRequest(
          [{ id: 's0', raw: 'viiu', text: '指出', alternatives: ['指出', '直出'], uncertain: true, userLocked: false, lang: 'zh' }],
          {
            requestId: id,
            clauseId: id,
            leftContext,
            settings: {
              aiBackend: 'openjev',
              openjevUrl: 'http://127.0.0.1:18765',
              openjevModel: 'openjev-local',
              openjevMinConfidence: 0.55,
              ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
              ollamaModel: DEFAULT_SETTINGS.ollamaModel,
            },
          }
        );

      const p1 = rescorer.rescore(mk('c1', '第一'), undefined, 'k1');
      const p2Old = rescorer.rescore(mk('c2-old', '旧二'), undefined, 'k2');
      const p2New = rescorer.rescore(mk('c2-new', '新二'), undefined, 'k2');

      await new Promise((r) => setTimeout(r, 15));
      expect(maxInFlight).toBe(1);
      expect(seenStates).toHaveLength(1);
      blockers.shift()?.();

      const r1 = await p1;
      const r2Old = await p2Old;
      expect(r1.aborted).toBeFalsy();
      expect(r2Old.aborted).toBe(true);

      await new Promise((r) => setTimeout(r, 15));
      expect(maxInFlight).toBe(1);
      expect(seenStates).toHaveLength(2);
      expect(seenStates[1]).toContain('新二');
      blockers.shift()?.();
      const r2New = await p2New;
      expect(r2New.patches).toEqual([
        {
          segmentId: 's0',
          newText: '直出',
          reason: 'openjev-direct-readout',
          confidence: 0.91,
          probabilities: { 直出: 0.91, 指出: 0.09 },
        },
      ]);

      // Cooldown tolerance: 2 timeouts stay online (uncertain bypassed anyway, check bypassCooldown=false via 'auto' mode)
      clearOpenJevHealthCache();
      let timeoutAttempts = 0;
      globalThis.fetch = vi.fn(async (_url, init) => {
        timeoutAttempts++;
        const sig = init?.signal as AbortSignal | undefined;
        return await new Promise<Response>((_resolve, reject) => {
          sig?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
        });
      }) as unknown as typeof fetch;

      const shortRescorer = new SemanticRescorer({ openjevTimeoutMs: 25, openjevCooldownMs: 5000 });
      const mkAuto = (id: string) =>
        makeRequest(
          [{ id: 's0', raw: 'viiu', text: '指出', alternatives: ['指出', '直出'], uncertain: false, userLocked: false, lang: 'zh' }],
          {
            requestId: id,
            clauseId: id,
            settings: {
              aiBackend: 'auto',
              openjevUrl: 'http://127.0.0.1:18765',
              openjevModel: 'openjev-local',
              openjevMinConfidence: 0.55,
              ollamaUrl: DEFAULT_SETTINGS.ollamaUrl,
              ollamaModel: DEFAULT_SETTINGS.ollamaModel,
            },
          }
        );

      await shortRescorer.rescore(mkAuto('t1'));
      await shortRescorer.rescore(mkAuto('t2'));
      expect(timeoutAttempts).toBe(2);
      // 3rd timeout triggers cooldown, so 4th call immediately skips fetch
      await shortRescorer.rescore(mkAuto('t3'));
      await shortRescorer.rescore(mkAuto('t4'));
      expect(timeoutAttempts).toBe(3);

      rescorer.dispose();
      shortRescorer.dispose();
    });

    it('CANCEL_RESCORE aborts only matching scoped clause in service-worker without poisoning OpenJev health', async () => {
      clearInFlightRescores();
      clearOpenJevHealthCache();
      swRescorer.resetNegativeCache();

      const abortedIds: string[] = [];
      let fetchCount = 0;
      globalThis.fetch = vi.fn((_url: string, init?: RequestInit) => {
        const idx = ++fetchCount;
        const body = JSON.parse(String(init?.body ?? '{}')) as { state?: string };
        const stateTag = `${idx}:${body.state ?? ''}`;
        const sig = init?.signal;
        return new Promise<Response>((resolve, reject) => {
          if (stateTag.includes('hang')) {
            sig?.addEventListener(
              'abort',
              () => {
                abortedIds.push(stateTag);
                reject(new DOMException('Aborted', 'AbortError'));
              },
              { once: true }
            );
          } else {
            resolve({
              ok: true,
              json: async () => ({
                answers: {
                  s0: { type: 'choice', answer: '字', confidence: 0.93, probabilities: { 资: 0.04, 字: 0.93 } },
                },
              }),
            } as unknown as Response);
          }
        });
      }) as unknown as typeof fetch;

      const hangReq = makeRequest(
        [
          {
            id: 's0',
            raw: 'zi',
            text: '资',
            alternatives: ['资', '字', '自', '子'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
          },
        ],
        {
          requestId: 'hang-1',
          clauseId: 'clause_shared',
          leftContext: 'hang',
          settings: { ...DEFAULT_SETTINGS, aiBackend: 'openjev', openjevUrl: 'http://127.0.0.1:8765' },
        }
      );
      const otherTabReq = makeRequest(
        [
          {
            id: 's0',
            raw: 'zi',
            text: '资',
            alternatives: ['资', '字', '自', '子'],
            uncertain: true,
            userLocked: false,
            lang: 'zh',
          },
        ],
        {
          requestId: 'ok-tab10',
          clauseId: 'clause_shared',
          leftContext: 'fast',
          settings: { ...DEFAULT_SETTINGS, aiBackend: 'openjev', openjevUrl: 'http://127.0.0.1:8765' },
        }
      );

      const pTab9Hang = handleRuntimeMessage(
        { type: 'RESCORE_CLAUSE', payload: hangReq },
        { tab: { id: 9 }, frameId: 0 } as chrome.runtime.MessageSender
      ) as Promise<RescoreResponse | null>;
      const pTab10Ok = handleRuntimeMessage(
        { type: 'RESCORE_CLAUSE', payload: otherTabReq },
        { tab: { id: 10 }, frameId: 0 } as chrome.runtime.MessageSender
      ) as Promise<RescoreResponse | null>;

      await new Promise((r) => setTimeout(r, 15));
      const cancelAck = await handleRuntimeMessage(
        { type: 'CANCEL_RESCORE', payload: { clauseId: 'clause_shared' } },
        { tab: { id: 9 }, frameId: 0 } as chrome.runtime.MessageSender
      );
      expect(cancelAck).toEqual({ ok: true });

      const [resTab9, resTab10] = await Promise.all([pTab9Hang, pTab10Ok]);
      expect(resTab9?.aborted).toBe(true);
      expect(abortedIds.length).toBe(1);
      expect(resTab10?.aborted).toBeUndefined();
      expect(resTab10?.patches).toEqual([
        expect.objectContaining({ segmentId: 's0', newText: '字' }),
      ]);
      // Cancellation must NOT blacklist OpenJev cooldown
      const healthRes = await swRescorer.rescore(otherTabReq);
      expect(healthRes.backendUsed).toBe('openjev');
    });
  });
});

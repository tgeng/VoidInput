// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { VoidInputController } from '../src/content/controller';
import { JointDecoder } from '../src/core/decoder';
import { DEFAULT_SETTINGS, STORAGE_KEY_SETTINGS } from '../src/shared/constants';
import { analyzeCorrections } from '../src/core/correction-analyzer';
import lexiconJson from '../src/data/lexicon.generated.json';
import type { CorrectionLogEntry, LexiconData, VoidInputSettings } from '../src/shared/types';

const lexicon = lexiconJson as unknown as LexiconData;

function fireKey(
  target: HTMLElement,
  key: string,
  opts: Partial<KeyboardEventInit> = {}
): KeyboardEvent {
  const ev = new KeyboardEvent('keydown', {
    key,
    bubbles: true,
    cancelable: true,
    ...opts,
  });
  target.dispatchEvent(ev);
  if (key === 'Shift') {
    target.dispatchEvent(
      new KeyboardEvent('keyup', { key: 'Shift', bubbles: true, cancelable: true })
    );
  }
  return ev;
}

describe('Opt-in local reselect correction logging & offline analyzer', () => {
  let controller: VoidInputController | null = null;
  const origChrome = (globalThis as unknown as { chrome?: unknown }).chrome;
  const origFetch = globalThis.fetch;

  beforeEach(() => {
    document.body.innerHTML = `
      <input id="txt" type="text" />
      <input id="pwd" type="password" />
    `;
  });

  afterEach(() => {
    controller?.destroy();
    controller = null;
    (globalThis as unknown as { chrome?: unknown }).chrome = origChrome;
    globalThis.fetch = origFetch;
    vi.restoreAllMocks();
  });

  it('defaults logCorrections to false and emits no LOG_CORRECTION messages', async () => {
    const sent: unknown[] = [];
    (globalThis as unknown as { chrome?: unknown }).chrome = {
      runtime: {
        sendMessage: vi.fn(async (msg: unknown) => {
          sent.push(msg);
          return { ok: true };
        }),
      },
    };
    expect(DEFAULT_SETTINGS.logCorrections).toBe(false);

    controller = new VoidInputController({
      doc: document,
      lexicon,
      learningFlushDelayMs: 5,
      settings: { defaultActive: true },
    });
    await controller.init();

    const input = document.getElementById('txt') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    fireKey(input, 'l');
    fireKey(input, 'e');
    fireKey(input, 'Shift');
    fireKey(input, '2');
    controller.flushPendingLearnings(true);

    expect(sent.filter((m) => (m as { type?: string }).type === 'LOG_CORRECTION')).toHaveLength(0);
  });

  it('emits structured LOG_CORRECTION payload on reselect when enabled and skips password inputs', async () => {
    const sent: Array<{ type: string; payload?: CorrectionLogEntry }> = [];
    (globalThis as unknown as { chrome?: unknown }).chrome = {
      runtime: {
        sendMessage: vi.fn(async (msg: { type: string; payload?: CorrectionLogEntry }) => {
          sent.push(msg);
          return { ok: true };
        }),
      },
    };

    controller = new VoidInputController({
      doc: document,
      lexicon,
      learningFlushDelayMs: 5,
      settings: { defaultActive: true, logCorrections: true },
    });
    await controller.init();

    const input = document.getElementById('txt') as HTMLInputElement;
    input.focus();
    input.dispatchEvent(new FocusEvent('focusin', { bubbles: true }));
    fireKey(input, 'l');
    fireKey(input, 'e');
    expect(input.value).toBe('了');
    fireKey(input, 'Shift');
    fireKey(input, '2');
    expect(input.value).not.toBe('了');
    controller.flushPendingLearnings(true);

    const logs = sent.filter((m) => m.type === 'LOG_CORRECTION');
    expect(logs).toHaveLength(1);
    const entry = logs[0].payload!;
    expect(entry.source).toBe('reselect');
    expect(entry.scheme).toBe('xiaohe');
    expect(entry.initialText).toBe('了');
    expect(entry.finalText).toBe(input.value);
    expect(entry.correctionId).toBeTruthy();
    expect(entry.edits.length).toBeGreaterThan(0);
    expect(entry.edits[0].from).toBe('了');
    expect(entry.edits[0].to).toBe(input.value);

    // Password input must never emit correction logs even if invoked directly
    const pwd = document.getElementById('pwd') as HTMLInputElement;
    const ctrlAny = controller as unknown as {
      emitCorrectionLog: (
        clause: unknown,
        committed: Array<{ raw: string; text: string; prevText?: string; replacedText?: string }>,
        leftContext: string,
        ts: number
      ) => void;
    };
    ctrlAny.emitCorrectionLog(
      {
        id: 'pwd_clause',
        element: pwd,
        segments: [{ raw: 'le', text: '乐', lang: 'zh' }],
        initialCorrectionSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
        initialCorrectionOverrides: [],
      },
      [{ raw: 'le', text: '乐', prevText: undefined, replacedText: '了' }],
      '',
      Date.now()
    );
    expect(sent.filter((m) => m.type === 'LOG_CORRECTION')).toHaveLength(1);

    // Opening preview and pressing Esc must NOT freeze initialSnapshot prematurely
    const fresh = document.getElementById('txt') as HTMLInputElement;
    fresh.value = '';
    fresh.setSelectionRange(0, 0);
    fireKey(fresh, 'Enter');
    fresh.focus();
    fireKey(fresh, 'w');
    fireKey(fresh, 'o');
    fireKey(fresh, 'Shift');
    fireKey(fresh, 'Escape');
    fireKey(fresh, 'm');
    fireKey(fresh, 'f');
    expect(fresh.value).toBe('我们');
    fireKey(fresh, 'Shift');
    fireKey(fresh, '2');
    controller.flushPendingLearnings(true);
    const logsAfterEsc = sent.filter((m) => m.type === 'LOG_CORRECTION');
    expect(logsAfterEsc).toHaveLength(2);
    expect(logsAfterEsc[1].payload!.initialText).toBe('我们');
  });

  it('service worker forwards LOG_CORRECTION only when enabled, non-incognito, and loopback HTTP', async () => {
    const fetchMock = vi.fn(async () => new Response('{"ok":true}', { status: 200 }));
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    let storedSettings: Partial<VoidInputSettings> = {
      ...DEFAULT_SETTINGS,
      logCorrections: true,
      openjevUrl: 'http://127.0.0.1:8765',
    };
    (globalThis as unknown as { chrome?: unknown }).chrome = {
      storage: {
        local: {
          get: vi.fn(async (key: string) =>
            key === STORAGE_KEY_SETTINGS ? { [STORAGE_KEY_SETTINGS]: storedSettings } : {}
          ),
          set: vi.fn(async () => undefined),
        },
      },
      runtime: {
        onMessage: { addListener: vi.fn() },
      },
      commands: {
        onCommand: { addListener: vi.fn() },
      },
    };

    const { handleRuntimeMessage } = await import('../src/background/service-worker');
    const sample: CorrectionLogEntry = {
      correctionId: 'c1',
      ts: 1000,
      scheme: 'xiaohe',
      source: 'reselect',
      leftContext: '',
      initialText: '了',
      finalText: '乐',
      initialSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
      finalSegments: [{ raw: 'le', text: '乐', lang: 'zh' }],
      aiOverrides: [],
      edits: [{ raw: 'le', from: '了', to: '乐' }],
    };

    // Incognito rejected
    expect(
      await handleRuntimeMessage(
        { type: 'LOG_CORRECTION', payload: sample },
        { tab: { incognito: true } } as chrome.runtime.MessageSender
      )
    ).toEqual({ ok: false });
    expect(fetchMock).not.toHaveBeenCalled();

    // Non-loopback URL rejected
    storedSettings = { ...storedSettings, openjevUrl: 'https://example.com' };
    expect(
      await handleRuntimeMessage({ type: 'LOG_CORRECTION', payload: sample })
    ).toEqual({ ok: false });
    expect(fetchMock).not.toHaveBeenCalled();

    // Disabled rejected
    storedSettings = { ...storedSettings, openjevUrl: 'http://127.0.0.1:8765', logCorrections: false };
    expect(
      await handleRuntimeMessage({ type: 'LOG_CORRECTION', payload: sample })
    ).toEqual({ ok: false });
    expect(fetchMock).not.toHaveBeenCalled();

    // Enabled + loopback + non-incognito forwards to /v1/corrections
    storedSettings = { ...storedSettings, logCorrections: true };
    expect(
      await handleRuntimeMessage({ type: 'LOG_CORRECTION', payload: sample })
    ).toEqual({ ok: true });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const call0 = (fetchMock.mock.calls as unknown[][])[0];
    expect(call0?.[0]).toBe('http://127.0.0.1:8765/v1/corrections');
    expect((call0?.[1] as RequestInit | undefined)?.redirect).toBe('error');
    expect((call0?.[1] as RequestInit | undefined)?.credentials).toBe('omit');
  });

  it('analyzeCorrections deduplicates by correctionId and classifies all 3 buckets', () => {
    const decoder = new JointDecoder(lexicon);
    const entries: CorrectionLogEntry[] = [
      // Duplicate correctionId: only newer ts=200 should count (layer1_wrong_ranking)
      {
        correctionId: 'dup1',
        ts: 100,
        scheme: 'xiaohe',
        source: 'reselect',
        leftContext: '',
        initialText: '了',
        finalText: '勒',
        initialSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
        finalSegments: [{ raw: 'le', text: '勒', lang: 'zh' }],
        aiOverrides: [],
        edits: [{ raw: 'le', from: '了', to: '勒' }],
      },
      {
        correctionId: 'dup1',
        ts: 200,
        scheme: 'xiaohe',
        source: 'reselect',
        leftContext: '',
        initialText: '了',
        finalText: '乐',
        initialSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
        finalSegments: [{ raw: 'le', text: '乐', lang: 'zh' }],
        aiOverrides: [],
        edits: [{ raw: 'le', from: '了', to: '乐' }],
      },
      // OpenJev overrode Layer 1's "了" with "乐", user fixed back to "了"
      {
        correctionId: 'ai1',
        ts: 300,
        scheme: 'xiaohe',
        source: 'reselect',
        leftContext: '',
        initialText: '乐',
        finalText: '了',
        initialSegments: [{ raw: 'le', text: '乐', lang: 'zh', aiResolved: true }],
        finalSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
        aiOverrides: [{ rawStart: 0, rawEnd: 2, raw: 'le', text: '乐', lang: 'zh' }],
        edits: [{ raw: 'le', from: '乐', to: '了' }],
      },
      // Missing candidate (synthetic Hanzi not in 'le')
      {
        correctionId: 'miss1',
        ts: 400,
        scheme: 'xiaohe',
        source: 'reselect',
        leftContext: '',
        initialText: '了',
        finalText: '龘',
        initialSegments: [{ raw: 'le', text: '了', lang: 'zh' }],
        finalSegments: [{ raw: 'le', text: '龘', lang: 'zh' }],
        aiOverrides: [],
        edits: [{ raw: 'le', from: '了', to: '龘' }],
      },
    ];

    const report = analyzeCorrections(entries, decoder);
    expect(report.totalRawEntries).toBe(4);
    expect(report.deduplicatedEntries).toBe(3);
    expect(report.totalEdits).toBe(3);
    expect(report.buckets.layer1_wrong_ranking).toBe(1);
    expect(report.buckets.openjev_overrode_layer1).toBe(1);
    expect(report.buckets.layer1_wrong_candidate_missing).toBe(1);
  });
});

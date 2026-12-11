/**
 * Scientific Ablation Evaluation Script:
 * Compares Layer 1 Only vs Heuristic vs Local OpenJev (`logprob` uncertain-only,
 * `logprob` broadened, and optional `direct_letter`) on the 60-sentence Unseen Holdout Set.
 *
 * Usage:
 *   1. Start local OpenJev server:
 *      python3 scripts/openjev-server.py --preset qwen2.5-0.5b --port 8765
 *   2. Run benchmark:
 *      OPENJEV_URL=http://127.0.0.1:8765 npm run eval:openjev
 */

import lexiconJson from '../src/data/lexicon.generated.json';
import { rescoreHeuristically } from '../src/ai/heuristic-rescorer';
import { buildOpenJevRequest, parseOpenJevResponse } from '../src/ai/openjev';
import { JointDecoder, renderSegmentsWithSpans, type ClauseToken } from '../src/core/decoder';
import type { DecodedSegment, LexiconData, RescorePatch, RescoreRequest } from '../src/shared/types';
import { HOLDOUT_MIXED_CASES, type HoldoutCase } from '../tests/fixtures/holdout-mixed-cases';

const lexicon = lexiconJson as unknown as LexiconData;
const decoder = new JointDecoder(lexicon);
const openjevUrl = (process.env.OPENJEV_URL || 'http://127.0.0.1:8765').replace(/\/+$/, '');
const minConfidence = Number(process.env.OPENJEV_MIN_CONF || '0.55');
const runDirectLetter = process.env.RUN_LETTER === '1';

function tokenizeSimple(input: string): ClauseToken[] {
  const tokens: ClauseToken[] = [];
  let buf = '';
  const flush = () => {
    if (buf) {
      tokens.push({ kind: 'word', raw: buf });
      buf = '';
    }
  };
  for (const ch of input) {
    if (ch === ' ') {
      flush();
      tokens.push({ kind: 'space', raw: ' ' });
    } else if (/[,.?!;:]/.test(ch)) {
      flush();
      tokens.push({ kind: 'punct', raw: ch });
    } else {
      buf += ch;
    }
  }
  flush();
  return tokens;
}

function applyPatches(segs: DecodedSegment[], patches: RescorePatch[]): DecodedSegment[] {
  const cloned = segs.map((s) => ({ ...s, alternatives: [...s.alternatives] }));
  for (const p of patches) {
    const seg = cloned.find((s) => s.id === p.segmentId);
    if (!seg || seg.userLocked || !seg.alternatives.includes(p.newText)) continue;
    seg.text = p.newText;
    if (seg.lang !== 'punct') {
      seg.lang = /^[\x00-\x7F]+$/.test(p.newText) ? 'en' : 'zh';
    }
  }
  return cloned;
}

function makeRescoreReq(segs: DecodedSegment[], pageHeading = ''): RescoreRequest {
  return {
    requestId: 'eval',
    pageSummary: pageHeading,
    domainKind: 'generic',
    leftContext: '',
    segments: segs.map((s) => ({
      id: s.id,
      raw: s.raw,
      text: s.text,
      alternatives: s.alternatives,
      uncertain: s.uncertain,
      userLocked: s.userLocked,
      lang: s.lang,
    })),
    settings: {
      aiBackend: 'openjev',
      openjevUrl,
      openjevModel: 'openjev-local',
      openjevMinConfidence: minConfidence,
      ollamaUrl: 'http://127.0.0.1:11434',
      ollamaModel: 'qwen2.5:0.5b',
    },
  };
}

async function callOpenJev(
  req: RescoreRequest,
  mode: 'logprob' | 'direct_letter',
  broaden: boolean
): Promise<{ rawJson: unknown; patches: RescorePatch[]; latencyMs: number; slots: number }> {
  const payload = buildOpenJevRequest(req, 'openjev-local', broaden);
  if (!payload) return { rawJson: null, patches: [], latencyMs: 0, slots: 0 };
  const slots = Object.keys(payload.questions).length;
  const t0 = performance.now();
  const res = await fetch(`${openjevUrl}/v1/systemone`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...payload, mode }),
  });
  if (!res.ok) throw new Error(`OpenJev HTTP ${res.status}`);
  const rawJson = (await res.json()) as unknown;
  const latencyMs = Math.round(performance.now() - t0);
  const patches = parseOpenJevResponse(rawJson, req, minConfidence) ?? [];
  return { rawJson, patches, latencyMs, slots };
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p));
  return sorted[idx];
}

async function runHoldout(rows: HoldoutCase[], openjevAvailable: boolean): Promise<void> {
  let l1Exact = 0;
  let heurExact = 0;
  let ojBroadExact = 0;
  let ojLetterExact = 0;

  let l1FocusHit = 0;
  let heurFocusHit = 0;
  let ojBroadFocusHit = 0;
  let ojLetterFocusHit = 0;
  let totalFocus = 0;

  let ojFocusWins = 0;
  let ojFocusRegressions = 0;
  let ojSentenceFixes = 0;
  let ojSentenceRegressions = 0;

  const broadLatencies: number[] = [];
  const letterLatencies: number[] = [];
  const sampleWins: string[] = [];
  const sampleRegressions: string[] = [];
  const sampleMisses: string[] = [];

  const cachedRuns: Array<{
    row: HoldoutCase;
    segs: DecodedSegment[];
    req: RescoreRequest;
    l1Text: string;
    heurText: string;
    rawJson: unknown;
  }> = [];

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const segs = decoder.decodeClause(tokenizeSimple(row.typed), {
      autoSpaceCjkLatin: true,
      autoPunctuation: true,
    });
    const l1Text = renderSegmentsWithSpans(segs, true).text;
    const req = makeRescoreReq(segs, row.pageHeading || '');

    const heurPatches = rescoreHeuristically(req);
    const heurText = renderSegmentsWithSpans(applyPatches(segs, heurPatches), true).text;

    if (l1Text === row.expected) l1Exact++;
    if (heurText === row.expected) heurExact++;

    let ojBroadText = l1Text;
    let ojLetterText = l1Text;

    if (openjevAvailable) {
      const rBroad = await callOpenJev(req, 'logprob', true);
      if (rBroad.slots > 0) broadLatencies.push(rBroad.latencyMs);
      cachedRuns.push({ row, segs, req, l1Text, heurText, rawJson: rBroad.rawJson });
      ojBroadText = renderSegmentsWithSpans(applyPatches(segs, rBroad.patches), true).text;
      if (ojBroadText === row.expected) ojBroadExact++;

      if (l1Text !== row.expected && ojBroadText === row.expected) {
        ojSentenceFixes++;
      } else if (l1Text === row.expected && ojBroadText !== row.expected) {
        ojSentenceRegressions++;
        sampleRegressions.push(`  - [REG ${row.id}] exp="${row.expected}" | OJ="${ojBroadText}"`);
      }

      if (runDirectLetter) {
        const rLet = await callOpenJev(req, 'direct_letter', false);
        if (rLet.slots > 0) letterLatencies.push(rLet.latencyMs);
        ojLetterText = renderSegmentsWithSpans(applyPatches(segs, rLet.patches), true).text;
        if (ojLetterText === row.expected) ojLetterExact++;
      }
    }

    for (const fw of row.focusWords) {
      totalFocus++;
      const l1Ok = l1Text.includes(fw);
      const hOk = heurText.includes(fw);
      if (l1Ok) l1FocusHit++;
      if (hOk) heurFocusHit++;
      if (openjevAvailable) {
        const ojOk = ojBroadText.includes(fw);
        if (ojOk) ojBroadFocusHit++;
        if (!hOk && ojOk) {
          ojFocusWins++;
          sampleWins.push(
            `  + [${row.id}] focus="${fw}" | Heur="${heurText}" -> OpenJev="${ojBroadText}"`
          );
        } else if (hOk && !ojOk) {
          ojFocusRegressions++;
          sampleRegressions.push(
            `  - [FOCUS-REG ${row.id}] focus="${fw}" | Heur="${heurText}" -> OpenJev="${ojBroadText}"`
          );
        } else if (!ojOk && sampleMisses.length < 15) {
          sampleMisses.push(
            `  . [${row.id}] focus="${fw}" | exp="${row.expected}" | OJ="${ojBroadText}"`
          );
        }
        if (runDirectLetter && ojLetterText.includes(fw)) {
          ojLetterFocusHit++;
        }
      }
    }

    if (openjevAvailable && (i + 1) % 10 === 0) {
      console.log(
        `  ... progress ${i + 1}/${rows.length} | focus so far: L1=${l1FocusHit}/${totalFocus}, Heur=${heurFocusHit}/${totalFocus}, OpenJev(LP)=${ojBroadFocusHit}/${totalFocus}`
      );
    }
  }

  const pct = (n: number, d: number) => (d === 0 ? '0%' : `${Math.round((n / d) * 100)}%`);
  console.log(`\n==================== UNSEEN HOLDOUT BENCHMARK (${rows.length} sentences, ${totalFocus} focus targets) ====================`);
  console.log(
    `Layer 1 Only          : ${l1Exact}/${rows.length} exact (${pct(l1Exact, rows.length)}) | focus: ${l1FocusHit}/${totalFocus} (${pct(l1FocusHit, totalFocus)})`
  );
  console.log(
    `Layer 1 + Heuristic   : ${heurExact}/${rows.length} exact (${pct(heurExact, rows.length)}) | focus: ${heurFocusHit}/${totalFocus} (${pct(heurFocusHit, totalFocus)})`
  );

  if (openjevAvailable) {
    console.log(
      `Layer 1 + OpenJev(LP) : ${ojBroadExact}/${rows.length} exact (${pct(ojBroadExact, rows.length)}) | focus: ${ojBroadFocusHit}/${totalFocus} (${pct(ojBroadFocusHit, totalFocus)}) | vs Heur focus: +${ojFocusWins} / -${ojFocusRegressions} | sent fixes: +${ojSentenceFixes} / -${ojSentenceRegressions} | p50=${percentile(broadLatencies, 0.5)}ms, p95=${percentile(broadLatencies, 0.95)}ms`
    );
    if (runDirectLetter) {
      console.log(
        `Layer 1 + OpenJev(A/B): ${ojLetterExact}/${rows.length} exact (${pct(ojLetterExact, rows.length)}) | focus: ${ojLetterFocusHit}/${totalFocus} (${pct(ojLetterFocusHit, totalFocus)}) | p50=${percentile(letterLatencies, 0.5)}ms`
      );
    }

    console.log('\nConfidence-gating threshold sweep (same OpenJev logprob responses, 0 extra compute):');
    for (const thresh of [0.5, 0.55, 0.65, 0.75, 0.85]) {
      let ex = 0;
      let fh = 0;
      let fWins = 0;
      let fRegs = 0;
      let sRegs = 0;
      for (const c of cachedRuns) {
        const patches = c.rawJson ? parseOpenJevResponse(c.rawJson, c.req, thresh) ?? [] : [];
        const txt = renderSegmentsWithSpans(applyPatches(c.segs, patches), true).text;
        if (txt === c.row.expected) ex++;
        if (c.l1Text === c.row.expected && txt !== c.row.expected) sRegs++;
        for (const fw of c.row.focusWords) {
          const hOk = c.heurText.includes(fw);
          const oOk = txt.includes(fw);
          if (oOk) fh++;
          if (!hOk && oOk) fWins++;
          if (hOk && !oOk) fRegs++;
        }
      }
      console.log(
        `  minConf=${thresh.toFixed(2)}: ${ex}/${rows.length} exact (${pct(ex, rows.length)}) | focus: ${fh}/${totalFocus} (${pct(fh, totalFocus)}) | vs Heur: +${fWins}/-${fRegs} | sentRegs: ${sRegs}`
      );
    }

    if (sampleWins.length > 0) {
      console.log(`\nOpenJev(logprob) wins over Heuristic on UNSEEN holdout (${sampleWins.length}):`);
      for (const w of sampleWins) console.log(w);
    }
    if (sampleRegressions.length > 0) {
      console.log(`\nOpenJev(logprob) regressions (${sampleRegressions.length}):`);
      for (const r of sampleRegressions) console.log(r);
    }
    if (sampleMisses.length > 0) {
      console.log(`\nRemaining misses (${sampleMisses.length} shown):`);
      for (const m of sampleMisses) console.log(m);
    }
  }
}

async function main(): Promise<void> {
  let openjevAvailable = false;
  try {
    const h = await fetch(`${openjevUrl}/health`);
    if (h.ok) {
      const info = (await h.json()) as { model?: string; mode?: string };
      openjevAvailable = true;
      console.log(
        `[eval-openjev] Connected to ${openjevUrl} -> model=${info.model}, mode=${info.mode}, minConf=${minConfidence}`
      );
    }
  } catch {
    console.log(`[eval-openjev] OpenJev server not running at ${openjevUrl}; running Layer 1 + Heuristic baseline only.`);
  }

  await runHoldout(HOLDOUT_MIXED_CASES, openjevAvailable);
}

void main();

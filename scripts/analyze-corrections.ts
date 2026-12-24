/**
 * Offline analyzer and optional OpenJev replay tool for opt-in local reselect logs
 * written by `scripts/openjev-server.py` (`POST /v1/corrections`, mode `0600`).
 *
 * Usage:
 *   npm run analyze:corrections
 *   npm run analyze:corrections -- --file ~/voidinput-openjev/corrections.jsonl
 *   OPENJEV_URL=http://127.0.0.1:8765 npm run analyze:corrections -- --replay-openjev
 */

import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import lexiconJson from '../src/data/lexicon.generated.json';
import { buildOpenJevRequest, parseOpenJevResponse } from '../src/ai/openjev';
import {
  analyzeCorrections,
  correctionSegmentsToTokens,
  deduplicateCorrections,
} from '../src/core/correction-analyzer';
import { JointDecoder } from '../src/core/decoder';
import type { CorrectionLogEntry, LexiconData, RescoreRequest } from '../src/shared/types';

async function replayOpenJev(
  deduped: CorrectionLogEntry[],
  decoder: JointDecoder,
  openjevUrl: string
): Promise<void> {
  let fixed = 0;
  let stillWrong = 0;
  let skipped = 0;
  const minConf = Number(process.env.OPENJEV_MIN_CONF || '0.55');

  for (const entry of deduped) {
    const tokens = correctionSegmentsToTokens(entry);
    if (tokens.length === 0) {
      skipped++;
      continue;
    }
    const prevScheme = decoder.getPinyinScheme();
    if (entry.scheme && entry.scheme !== prevScheme) {
      decoder.setPinyinScheme(entry.scheme);
    }
    const decoded = decoder.decodeClause(tokens, {
      leftContext: entry.leftContext || undefined,
    });
    if (entry.scheme && entry.scheme !== prevScheme) {
      decoder.setPinyinScheme(prevScheme);
    }
    const req: RescoreRequest = {
      requestId: `replay_${entry.correctionId}`,
      clauseId: `replay_${entry.correctionId}`,
      pageSummary: '',
      domainKind: 'generic',
      leftContext: entry.leftContext || '',
      segments: decoded,
      settings: {
        aiBackend: 'openjev',
        openjevUrl,
        openjevModel: 'openjev-local',
        openjevMinConfidence: minConf,
        pinyinScheme: entry.scheme,
        ollamaUrl: 'http://127.0.0.1:11434',
        ollamaModel: 'qwen2.5:0.5b',
      },
    };
    const wire = buildOpenJevRequest(req, 'openjev-local', true);
    if (!wire) {
      skipped++;
      continue;
    }
    const res = await fetch(`${openjevUrl.replace(/\/+$/, '')}/v1/systemone`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(wire),
    });
    if (!res.ok) {
      skipped++;
      continue;
    }
    const body = (await res.json()) as unknown;
    const patches = parseOpenJevResponse(body, req, minConf) ?? [];
    const patchMap = new Map(patches.map((p) => [p.segmentId, p.newText]));
    const afterText = decoded.map((s) => patchMap.get(s.id) ?? s.text).join('');
    if (afterText === entry.finalText) {
      fixed++;
    } else {
      stillWrong++;
    }
  }
  console.log(
    `[OpenJev Replay] fixed=${fixed} stillWrong=${stillWrong} skipped=${skipped}`
  );
}

function loadJsonl(filePath: string): CorrectionLogEntry[] {
  if (!fs.existsSync(filePath)) {
    throw new Error(`Corrections log not found: ${filePath}`);
  }
  const lines = fs.readFileSync(filePath, 'utf-8').split(/\r?\n/);
  const entries: CorrectionLogEntry[] = [];
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      entries.push(JSON.parse(trimmed) as CorrectionLogEntry);
    } catch {
      // Skip malformed trailing line
    }
  }
  return entries;
}

async function main(): Promise<void> {
  const args = process.argv.slice(2);
  let filePath = path.join(os.homedir(), 'voidinput-openjev', 'corrections.jsonl');
  let doReplay = false;
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--file' && args[i + 1]) {
      filePath = args[++i];
    } else if (args[i] === '--replay-openjev') {
      doReplay = true;
    }
  }
  const entries = loadJsonl(filePath);
  const decoder = new JointDecoder(lexiconJson as unknown as LexiconData);
  const report = analyzeCorrections(entries, decoder);
  console.log(
    `Corrections: raw=${report.totalRawEntries}, deduped=${report.deduplicatedEntries}, edits=${report.totalEdits}`
  );
  console.log(
    `Buckets: openjev_overrode_layer1=${report.buckets.openjev_overrode_layer1}, ` +
      `layer1_wrong_ranking=${report.buckets.layer1_wrong_ranking}, ` +
      `layer1_wrong_candidate_missing=${report.buckets.layer1_wrong_candidate_missing}`
  );
  if (report.topPatterns.length > 0) {
    console.log('\nTop recurring corrections:');
    for (const p of report.topPatterns) {
      console.log(`  ${String(p.count).padStart(3)}x  [${p.bucket}]  ${p.key}`);
    }
  }
  if (doReplay) {
    const openjevUrl = (process.env.OPENJEV_URL || 'http://127.0.0.1:8765').replace(/\/+$/, '');
    await replayOpenJev(deduplicateCorrections(entries), decoder, openjevUrl);
  }
}

void main();

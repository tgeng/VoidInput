#!/usr/bin/env node
/**
 * Build script for 忘筌 · VoidInput Chrome Extension (MV3).
 * Produces a self-contained unpacked extension directory at `dist/`.
 */

import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const DIST_DIR = resolve(ROOT_DIR, 'dist');

const isProd = process.argv.includes('--prod');
const uiOnly = process.argv.includes('--ui-only');

function ensureDir(dir) {
  mkdirSync(dir, { recursive: true });
}

function copyFileChecked(srcRel, destRel) {
  const src = resolve(ROOT_DIR, srcRel);
  const dest = resolve(DIST_DIR, destRel);
  if (!existsSync(src)) {
    throw new Error(`Missing required build asset: ${srcRel}`);
  }
  ensureDir(dirname(dest));
  copyFileSync(src, dest);
}

async function buildBundle(entryRel, outfileRel, format) {
  const entry = resolve(ROOT_DIR, entryRel);
  if (!existsSync(entry)) {
    throw new Error(`Missing entry point: ${entryRel}`);
  }
  await esbuild.build({
    entryPoints: [entry],
    outfile: resolve(DIST_DIR, outfileRel),
    bundle: true,
    format,
    platform: 'browser',
    target: ['chrome120'],
    minify: isProd,
    sourcemap: isProd ? false : 'inline',
    logLevel: 'info',
  });
}

async function main() {
  rmSync(DIST_DIR, { recursive: true, force: true });
  ensureDir(DIST_DIR);
  ensureDir(resolve(DIST_DIR, 'icons'));
  ensureDir(resolve(DIST_DIR, 'data'));

  const jobs = [
    buildBundle('src/ui/popup.ts', 'popup.js', 'iife'),
    buildBundle('src/ui/options.ts', 'options.js', 'iife'),
  ];

  if (!uiOnly) {
    jobs.push(
      buildBundle('src/content/index.ts', 'content.js', 'iife'),
      buildBundle('src/background/service-worker.ts', 'background.js', 'esm')
    );
  }

  await Promise.all(jobs);

  // Copy manifest and UI HTML files
  copyFileChecked('public/manifest.json', 'manifest.json');
  copyFileChecked('src/ui/popup.html', 'popup.html');
  copyFileChecked('src/ui/options.html', 'options.html');

  // Copy generated PNG icons
  const iconsDir = resolve(ROOT_DIR, 'public', 'icons');
  if (existsSync(iconsDir)) {
    for (const file of readdirSync(iconsDir)) {
      if (file.endsWith('.png')) {
        copyFileSync(resolve(iconsDir, file), resolve(DIST_DIR, 'icons', file));
      }
    }
  }

  // Copy generated lexicon JSON (unless --ui-only before dict build)
  const lexiconSrc = resolve(ROOT_DIR, 'src', 'data', 'lexicon.generated.json');
  if (existsSync(lexiconSrc)) {
    copyFileSync(lexiconSrc, resolve(DIST_DIR, 'data', 'lexicon.json'));
  } else if (!uiOnly) {
    throw new Error(
      'Missing src/data/lexicon.generated.json. Run `npm run build:dict` first.'
    );
  }

  console.log(`\n[VoidInput] Built extension bundle into ${DIST_DIR}`);
}

main().catch((err) => {
  console.error('[VoidInput] Build failed:', err instanceof Error ? err.message : err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Static Web Demo build script for 忘筌 · VoidInput.
 * Produces a self-contained static directory at `demo-dist/` ready for GitHub Pages
 * or any static HTTP server (including subpath hosting such as `/VoidInput/`).
 */

import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import esbuild from 'esbuild';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const DEMO_DIST_DIR = resolve(ROOT_DIR, 'demo-dist');
const LEXICON_PATH = resolve(ROOT_DIR, 'src', 'data', 'lexicon.generated.json');
const ICONS_DIR = resolve(ROOT_DIR, 'public', 'icons');

const isProd = process.argv.includes('--prod');

function ensureDir(dir) {
  mkdirSync(dir, { recursive: true });
}

function copyFileChecked(srcRel, destRel) {
  const src = resolve(ROOT_DIR, srcRel);
  const dest = resolve(DEMO_DIST_DIR, destRel);
  if (!existsSync(src)) {
    throw new Error(`Missing required demo asset: ${srcRel}`);
  }
  ensureDir(dirname(dest));
  copyFileSync(src, dest);
}

function ensureGeneratedAssets() {
  if (!existsSync(LEXICON_PATH)) {
    console.log('[VoidInput Demo] Generating lexicon JSON...');
    execFileSync(process.execPath, [resolve(__dirname, 'build-lexicon.mjs')], {
      cwd: ROOT_DIR,
      stdio: 'inherit',
    });
  }
  if (!existsSync(resolve(ICONS_DIR, 'icon128.png'))) {
    console.log('[VoidInput Demo] Generating PNG icons...');
    execFileSync(process.execPath, [resolve(__dirname, 'generate-icons.mjs')], {
      cwd: ROOT_DIR,
      stdio: 'inherit',
    });
  }
}

function pngDataUri(filePath) {
  if (!existsSync(filePath)) return '';
  return `data:image/png;base64,${readFileSync(filePath).toString('base64')}`;
}

async function buildSingleFileHtml() {
  const iifeResult = await esbuild.build({
    entryPoints: [resolve(ROOT_DIR, 'src', 'demo', 'demo.ts')],
    bundle: true,
    format: 'iife',
    platform: 'browser',
    target: ['es2022', 'chrome120', 'safari17'],
    minify: isProd,
    write: false,
    logLevel: 'silent',
  });
  const jsCode = iifeResult.outputFiles[0].text.replace(/<\/script/gi, '<\\/script');
  const cssCode = readFileSync(resolve(ROOT_DIR, 'src', 'demo', 'styles.css'), 'utf8').replace(
    /<\/style/gi,
    '<\\/style'
  );
  const lexiconJson = readFileSync(LEXICON_PATH, 'utf8').replace(/<\/script/gi, '\\u003c/script');
  const icon32 = pngDataUri(resolve(ICONS_DIR, 'icon32.png'));
  const icon128 = pngDataUri(resolve(ICONS_DIR, 'icon128.png'));

  let html = readFileSync(resolve(ROOT_DIR, 'src', 'demo', 'index.html'), 'utf8');
  if (icon32) {
    html = html.replaceAll('./icons/icon32.png', icon32);
  }
  if (icon128) {
    html = html.replaceAll('./icons/icon128.png', icon128);
  }
  html = html.replace(
    '<link rel="stylesheet" href="./styles.css" />',
    () => `<style>\n${cssCode}\n</style>`
  );
  html = html.replace(
    '<script type="module" src="./demo.js"></script>',
    () =>
      `<script id="voidinput-inline-lexicon" type="application/json">${lexiconJson}</script>\n` +
      `  <script>${jsCode}</script>`
  );

  const singlePath = resolve(DEMO_DIST_DIR, 'VoidInput-demo.html');
  writeFileSync(singlePath, html, 'utf8');
  const mb = (statSync(singlePath).size / (1024 * 1024)).toFixed(2);
  console.log(`[VoidInput Demo] Built standalone single-file demo: ${singlePath} (${mb} MB)`);
}

async function main() {
  ensureGeneratedAssets();

  rmSync(DEMO_DIST_DIR, { recursive: true, force: true });
  ensureDir(DEMO_DIST_DIR);
  ensureDir(resolve(DEMO_DIST_DIR, 'data'));
  ensureDir(resolve(DEMO_DIST_DIR, 'icons'));

  const outJs = resolve(DEMO_DIST_DIR, 'demo.js');
  await esbuild.build({
    entryPoints: [resolve(ROOT_DIR, 'src', 'demo', 'demo.ts')],
    outfile: outJs,
    bundle: true,
    format: 'esm',
    platform: 'browser',
    target: ['es2022', 'chrome120', 'safari17'],
    minify: isProd,
    sourcemap: isProd ? false : 'inline',
    logLevel: 'info',
  });

  copyFileChecked('src/demo/index.html', 'index.html');
  copyFileChecked('src/demo/styles.css', 'styles.css');
  copyFileSync(LEXICON_PATH, resolve(DEMO_DIST_DIR, 'data', 'lexicon.json'));

  if (existsSync(ICONS_DIR)) {
    for (const file of readdirSync(ICONS_DIR)) {
      const src = resolve(ICONS_DIR, file);
      if (statSync(src).isFile()) {
        copyFileSync(src, resolve(DEMO_DIST_DIR, 'icons', file));
      }
    }
  }

  await buildSingleFileHtml();

  const jsSizeKb = (statSync(outJs).size / 1024).toFixed(1);
  console.log(`\n[VoidInput Demo] Built static demo into ${DEMO_DIST_DIR} (demo.js: ${jsSizeKb} KB)`);
}

main().catch((err) => {
  console.error('[VoidInput Demo] Build failed:', err instanceof Error ? err.message : err);
  process.exit(1);
});

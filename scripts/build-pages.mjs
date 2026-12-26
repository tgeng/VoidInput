#!/usr/bin/env node
/**
 * Build the complete GitHub Pages static site into `pages-dist/`:
 *   - `/`             -> Flagship project homepage (`site/index.html`, Android primary + Chrome secondary)
 *   - `/privacy.html` -> Hosted bilingual Privacy Policy (`site/privacy.html`)
 *   - `/icons/`       -> App PNG icons (`public/icons/`)
 *   - `/demo/`        -> Full interactive Web Demo (`demo-dist/`)
 */

import { execFileSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, rmSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const SITE_DIR = resolve(ROOT_DIR, 'site');
const DEMO_DIST_DIR = resolve(ROOT_DIR, 'demo-dist');
const ICONS_DIR = resolve(ROOT_DIR, 'public', 'icons');
const PAGES_DIST_DIR = resolve(ROOT_DIR, 'pages-dist');

if (!existsSync(resolve(DEMO_DIST_DIR, 'index.html'))) {
  console.log('[VoidInput Pages] demo-dist not found; building Web Demo first...');
  execFileSync(process.execPath, [resolve(__dirname, 'build-demo.mjs'), '--prod'], {
    cwd: ROOT_DIR,
    stdio: 'inherit',
  });
}

rmSync(PAGES_DIST_DIR, { recursive: true, force: true });
mkdirSync(PAGES_DIST_DIR, { recursive: true });

// 1. Copy flagship homepage & privacy policy
cpSync(SITE_DIR, PAGES_DIST_DIR, { recursive: true });

// 2. Copy generated icons for favicon & branding
if (existsSync(ICONS_DIR)) {
  cpSync(ICONS_DIR, resolve(PAGES_DIST_DIR, 'icons'), { recursive: true });
}

// 3. Embed live interactive Web Demo under /demo/ (skip the 12MB single-file copy to keep Pages lean)
const demoTarget = resolve(PAGES_DIST_DIR, 'demo');
mkdirSync(demoTarget, { recursive: true });
cpSync(DEMO_DIST_DIR, demoTarget, {
  recursive: true,
  filter: (src) => !src.endsWith('VoidInput-demo.html'),
});

console.log(`[VoidInput Pages] Built GitHub Pages site into ${PAGES_DIST_DIR}`);

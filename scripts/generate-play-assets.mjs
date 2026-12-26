#!/usr/bin/env node
/**
 * Generate Google Play Store graphic assets for 忘筌 · VoidInput:
 *   1. play-store-assets/icon-512.png (512x512 Hi-Res App Icon, full-bleed)
 *   2. play-store-assets/feature-graphic-1024x500.png (1024x500 Feature Graphic)
 *
 * Uses local headless Chrome for pixel-exact Chinese/English typography and crisp SVG rendering.
 */

import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const OUT_DIR = resolve(ROOT_DIR, 'play-store-assets');
const CHROME_CANDIDATES = [
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
  '/usr/bin/chromium',
  '/usr/bin/chromium-browser',
];

const chromeBin = CHROME_CANDIDATES.find((p) => existsSync(p));
if (!chromeBin) {
  console.error('Could not find Chrome/Chromium binary to render Play Store graphics.');
  process.exit(1);
}

mkdirSync(OUT_DIR, { recursive: true });

function renderHtmlToPng(html, width, height, outPath) {
  const tmpHtml = resolve(OUT_DIR, `.tmp-${width}x${height}.html`);
  writeFileSync(tmpHtml, html, 'utf8');
  try {
    execFileSync(
      chromeBin,
      [
        '--headless=new',
        '--disable-gpu',
        '--hide-scrollbars',
        '--force-device-scale-factor=1',
        `--window-size=${width},${height}`,
        `--screenshot=${outPath}`,
        `file://${tmpHtml}`,
      ],
      { stdio: 'pipe' }
    );
  } finally {
    rmSync(tmpHtml, { force: true });
  }
}

// 1. 512x512 Hi-Res App Icon (matches Android ic_launcher_foreground.xml with subtle radial polish)
const iconHtml = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 512px;
    height: 512px;
    overflow: hidden;
    background: radial-gradient(circle at 32% 24%, #1E2838 0%, #161B22 58%, #0E1319 100%);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  svg { width: 512px; height: 512px; display: block; }
</style>
</head>
<body>
  <svg viewBox="0 0 108 108" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <radialGradient id="ringGlow" cx="50%" cy="50%" r="50%">
        <stop offset="55%" stop-color="#2F81F7" stop-opacity="0.28" />
        <stop offset="100%" stop-color="#2F81F7" stop-opacity="0" />
      </radialGradient>
      <linearGradient id="ringGrad" x1="20%" y1="15%" x2="80%" y2="85%">
        <stop offset="0%" stop-color="#58A6FF" />
        <stop offset="55%" stop-color="#2F81F7" />
        <stop offset="100%" stop-color="#1D63D8" />
      </linearGradient>
    </defs>
    <circle cx="54" cy="54" r="45" fill="url(#ringGlow)" />
    <path
      fill="url(#ringGrad)"
      d="M54,20C35.2,20 20,35.2 20,54s15.2,34 34,34 34,-15.2 34,-34S72.8,20 54,20zM54,79.5c-14.1,0 -25.5,-11.4 -25.5,-25.5S39.9,28.5 54,28.5 79.5,39.9 79.5,54 68.1,79.5 54,79.5z"
    />
    <path
      fill="#FFFFFF"
      d="M42.2,39L54,68L65.8,39L59.5,39L54,54.6L48.5,39Z"
    />
  </svg>
</body>
</html>`;

// Helper for flat-top hexagon SVG path centered at (cx, cy) with circumradius r
function flatHexPoints(cx, cy, r) {
  const pts = [];
  for (let i = 0; i < 6; i++) {
    const rad = (i * 60 * Math.PI) / 180;
    pts.push(`${(cx + r * Math.cos(rad)).toFixed(2)},${(cy + r * Math.sin(rad)).toFixed(2)}`);
  }
  return pts.join(' ');
}

const hx = 175;
const hy = 152;
const hr = 37;
const step = Math.sqrt(3) * hr + 3.5;
const hexRing = [
  { char: '汽', dx: 0, dy: 0, center: true },
  { char: '气', dx: 0, dy: -step, active: true },
  { char: '器', dx: step * Math.cos(-Math.PI / 6), dy: step * Math.sin(-Math.PI / 6) },
  { char: '企', dx: step * Math.cos(Math.PI / 6), dy: step * Math.sin(Math.PI / 6) },
  { char: '弃', dx: 0, dy: step },
  { char: '起', dx: step * Math.cos((5 * Math.PI) / 6), dy: step * Math.sin((5 * Math.PI) / 6) },
  { char: '契', dx: step * Math.cos((-5 * Math.PI) / 6), dy: step * Math.sin((-5 * Math.PI) / 6) },
];

const hexSvgCells = hexRing
  .map((c) => {
    const cx = hx + c.dx;
    const cy = hy + c.dy;
    const fill = c.active
      ? 'url(#hexActiveGrad)'
      : c.center
        ? 'rgba(47, 129, 247, 0.22)'
        : 'rgba(28, 35, 48, 0.92)';
    const stroke = c.active
      ? '#79C0FF'
      : c.center
        ? 'rgba(88, 166, 255, 0.72)'
        : 'rgba(139, 148, 158, 0.28)';
    const strokeW = c.active ? 2.2 : 1.3;
    const textColor = c.active ? '#FFFFFF' : c.center ? '#DCEBFF' : '#C9D1D9';
    const filterAttr = c.active ? 'filter="url(#blueGlow)"' : '';
    return `
      <g ${filterAttr}>
        <polygon points="${flatHexPoints(cx, cy, hr)}" fill="${fill}" stroke="${stroke}" stroke-width="${strokeW}" />
        <text x="${cx.toFixed(1)}" y="${(cy + 1).toFixed(1)}" text-anchor="middle" dominant-baseline="central"
              font-family="'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', sans-serif"
              font-size="${c.active ? 25 : 22}" font-weight="${c.active ? 700 : 500}" fill="${textColor}">${c.char}</text>
      </g>`;
  })
  .join('\n');

// 2. 1024x500 Play Store Feature Graphic
const featureHtml = `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1024px;
    height: 500px;
    overflow: hidden;
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'PingFang SC', 'Hiragino Sans GB', sans-serif;
    background:
      radial-gradient(circle at 78% 45%, rgba(47, 129, 247, 0.26) 0%, rgba(47, 129, 247, 0.04) 44%, transparent 70%),
      radial-gradient(circle at 18% 18%, rgba(88, 166, 255, 0.14) 0%, transparent 50%),
      linear-gradient(135deg, #0D1117 0%, #131924 55%, #0F1520 100%);
    color: #F0F6FC;
  }
  .canvas {
    position: relative;
    width: 1024px;
    height: 500px;
    padding: 46px 56px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 36px;
  }
  .grid-bg {
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(rgba(255, 255, 255, 0.025) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255, 255, 255, 0.025) 1px, transparent 1px);
    background-size: 36px 36px;
    pointer-events: none;
  }
  .left {
    position: relative;
    z-index: 2;
    flex: 1;
    max-width: 530px;
    display: flex;
    flex-direction: column;
    gap: 18px;
  }
  .brand-row {
    display: flex;
    align-items: center;
    gap: 16px;
  }
  .logo-badge {
    width: 62px;
    height: 62px;
    border-radius: 16px;
    background: linear-gradient(145deg, #1E2838, #121720);
    border: 1px solid rgba(88, 166, 255, 0.35);
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.45), 0 0 24px rgba(47, 129, 247, 0.22);
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .tagline-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(47, 129, 247, 0.14);
    border: 1px solid rgba(88, 166, 255, 0.34);
    color: #79C0FF;
    font-size: 13px;
    font-weight: 600;
    letter-spacing: 0.4px;
    width: fit-content;
  }
  h1 {
    font-size: 52px;
    font-weight: 800;
    letter-spacing: -0.5px;
    line-height: 1.08;
    color: #FFFFFF;
  }
  h1 span {
    color: #58A6FF;
    font-weight: 700;
  }
  .subtitle {
    font-size: 20px;
    line-height: 1.48;
    color: #B1BAC4;
    font-weight: 400;
  }
  .pills {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, max-content));
    gap: 10px 12px;
    margin-top: 8px;
  }
  .pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 9px 15px;
    border-radius: 12px;
    background: rgba(255, 255, 255, 0.055);
    border: 1px solid rgba(255, 255, 255, 0.12);
    backdrop-filter: blur(10px);
    font-size: 14.5px;
    font-weight: 600;
    color: #E6EDF3;
  }
  .pill strong {
    color: #58A6FF;
    font-size: 15px;
    line-height: 1;
  }
  .right {
    position: relative;
    z-index: 2;
    width: 372px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .editor-card {
    background: rgba(22, 27, 34, 0.84);
    border: 1px solid rgba(139, 148, 158, 0.25);
    border-radius: 20px;
    padding: 18px 20px 14px 20px;
    box-shadow: 0 22px 54px rgba(0, 0, 0, 0.52);
  }
  .editor-line {
    font-size: 24px;
    font-weight: 600;
    letter-spacing: 0.5px;
    color: #E6EDF3;
    display: flex;
    align-items: baseline;
    gap: 2px;
  }
  .hl-char {
    display: inline-block;
    padding: 1px 4px;
    border-radius: 6px;
    background: rgba(47, 129, 247, 0.22);
    border: 1.5px solid #58A6FF;
    color: #FFFFFF;
  }
  .caret {
    display: inline-block;
    width: 2.5px;
    height: 24px;
    background: #58A6FF;
    border-radius: 2px;
    margin: 0 2px;
    vertical-align: -3px;
    box-shadow: 0 0 8px rgba(88, 166, 255, 0.8);
  }
  .en-line {
    margin-top: 8px;
    font-size: 16px;
    color: #8B949E;
    display: flex;
    align-items: center;
    gap: 8px;
  }
  .en-word {
    color: #E6EDF3;
    font-weight: 600;
    padding-bottom: 2px;
    border-bottom: 2.5px solid #58A6FF;
  }
  .ai-badge {
    margin-left: auto;
    font-size: 11.5px;
    font-weight: 700;
    color: #3FB950;
    background: rgba(63, 185, 80, 0.14);
    border: 1px solid rgba(63, 185, 80, 0.35);
    padding: 3px 9px;
    border-radius: 999px;
  }
  .honeycomb-wrap {
    background: rgba(18, 23, 32, 0.72);
    border: 1px solid rgba(88, 166, 255, 0.22);
    border-radius: 22px;
    padding: 4px 10px 8px 10px;
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.45);
    display: flex;
    flex-direction: column;
    align-items: center;
  }
</style>
</head>
<body>
  <div class="canvas">
    <div class="grid-bg"></div>
    <div class="left">
      <div class="brand-row">
        <div class="logo-badge">
          <svg width="44" height="44" viewBox="0 0 108 108" xmlns="http://www.w3.org/2000/svg">
            <path fill="#2F81F7" d="M54,20C35.2,20 20,35.2 20,54s15.2,34 34,34 34,-15.2 34,-34S72.8,20 54,20zM54,79.5c-14.1,0 -25.5,-11.4 -25.5,-25.5S39.9,28.5 54,28.5 79.5,39.9 79.5,54 68.1,79.5 54,79.5z" />
            <path fill="#FFFFFF" d="M42.2,39L54,68L65.8,39L59.5,39L54,54.6L48.5,39Z" />
          </svg>
        </div>
        <div class="tagline-chip">得鱼而忘筌 · LOCAL-FIRST AI IME</div>
      </div>
      <h1>忘筌 <span>VoidInput</span></h1>
      <div class="subtitle">零选词框中英混输 · 端侧 AI 静默自愈<br />Zero-Popup Bilingual Keyboard for Android</div>
      <div class="pills">
        <div class="pill"><strong>⬡</strong><span>六边形蜂巢改字</span></div>
        <div class="pill"><strong>⊹</strong><span>空格全屏触控板</span></div>
        <div class="pill"><strong>✦</strong><span>自由口语听写</span></div>
        <div class="pill">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#58A6FF" stroke-width="2.3" stroke-linecap="round" stroke-linejoin="round">
            <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>
          </svg>
          <span>纯本地零后端</span>
        </div>
      </div>
    </div>

    <div class="right">
      <div class="editor-card">
        <div class="editor-line">
          <span>今天天</span><span class="hl-char">汽</span><span class="caret"></span><span>真好</span>
        </div>
        <div class="en-line">
          <span>混输 &amp; 滑行:</span>
          <span class="en-word">VoidInput</span>
          <span class="ai-badge">● On-Device AI</span>
        </div>
      </div>
      <div class="honeycomb-wrap">
        <svg width="350" height="304" viewBox="0 0 350 304" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="hexActiveGrad" x1="0%" y1="0%" x2="100%" y2="100%">
              <stop offset="0%" stop-color="#58A6FF" />
              <stop offset="100%" stop-color="#2563EB" />
            </linearGradient>
            <filter id="blueGlow" x="-40%" y="-40%" width="180%" height="180%">
              <feDropShadow dx="0" dy="0" stdDeviation="8" flood-color="#2F81F7" flood-opacity="0.7" />
            </filter>
          </defs>
          ${hexSvgCells}
        </svg>
      </div>
    </div>
  </div>
</body>
</html>`;

const iconOut = resolve(OUT_DIR, 'icon-512.png');
const featureOut = resolve(OUT_DIR, 'feature-graphic-1024x500.png');
renderHtmlToPng(iconHtml, 512, 512, iconOut);
renderHtmlToPng(featureHtml, 1024, 500, featureOut);

console.log(`Generated ${iconOut}`);
console.log(`Generated ${featureOut}`);

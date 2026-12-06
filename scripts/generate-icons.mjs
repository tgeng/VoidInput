#!/usr/bin/env node
/**
 * Zero-dependency PNG icon generator for 忘筌 · VoidInput.
 * Uses Node.js built-in `zlib` to encode crisp supersampled RGBA PNGs
 * at 16x16, 32x32, 48x48, and 128x128.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { deflateSync } from 'node:zlib';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = resolve(__dirname, '..');
const OUT_DIR = resolve(ROOT_DIR, 'public', 'icons');
const SIZES = [16, 32, 48, 128];

// Precompute CRC-32 lookup table for PNG chunks
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const typeBytes = Buffer.from(type, 'ascii');
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);

  const crcInput = Buffer.concat([typeBytes, data]);
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(crcInput), 0);

  return Buffer.concat([len, typeBytes, data, crc]);
}

function encodePngRgba(width, height, rgba) {
  const signature = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);

  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0; // compression
  ihdr[11] = 0; // filter
  ihdr[12] = 0; // interlace

  const stride = width * 4 + 1;
  const raw = Buffer.alloc(stride * height);
  for (let y = 0; y < height; y++) {
    const rowStart = y * stride;
    raw[rowStart] = 0; // filter type 0 (None)
    rgba.copy(raw, rowStart + 1, y * width * 4, (y + 1) * width * 4);
  }

  const compressed = deflateSync(raw, { level: 9 });
  return Buffer.concat([
    signature,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', compressed),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
}

function clamp(v, lo = 0, hi = 1) {
  return v < lo ? lo : v > hi ? hi : v;
}

function mix(a, b, t) {
  return a + (b - a) * t;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Signed distance to a rounded rectangle centered at (0,0) with half-extents (hx, hy) and corner radius r. */
function sdRoundedBox(px, py, hx, hy, r) {
  const qx = Math.abs(px) - hx + r;
  const qy = Math.abs(py) - hy + r;
  const out = Math.hypot(Math.max(qx, 0), Math.max(qy, 0));
  const inside = Math.min(Math.max(qx, qy), 0);
  return out + inside - r;
}

/** Distance from point p to line segment a->b. */
function sdSegment(px, py, ax, ay, bx, by) {
  const pax = px - ax;
  const pay = py - ay;
  const bax = bx - ax;
  const bay = by - ay;
  const lenSq = bax * bax + bay * bay || 1e-8;
  const h = clamp((pax * bax + pay * bay) / lenSq, 0, 1);
  return Math.hypot(pax - bax * h, pay - bay * h);
}

/** Distance from point p to quadratic Bezier curve p0->p1->p2 (sampled cleanly). */
function sdQuadBezier(px, py, x0, y0, x1, y1, x2, y2, steps = 20) {
  let minD = Infinity;
  let prevX = x0;
  let prevY = y0;
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const u = 1 - t;
    const cx = u * u * x0 + 2 * u * t * x1 + t * t * x2;
    const cy = u * u * y0 + 2 * u * t * y1 + t * t * y2;
    const d = sdSegment(px, py, prevX, prevY, cx, cy);
    if (d < minD) minD = d;
    prevX = cx;
    prevY = cy;
  }
  return minD;
}

function alphaOver(dst, srcR, srcG, srcB, srcA) {
  const a = clamp(srcA, 0, 1);
  if (a <= 0) return;
  const outA = a + dst.a * (1 - a);
  if (outA <= 1e-6) return;
  dst.r = (srcR * a + dst.r * dst.a * (1 - a)) / outA;
  dst.g = (srcG * a + dst.g * dst.a * (1 - a)) / outA;
  dst.b = (srcB * a + dst.b * dst.a * (1 - a)) / outA;
  dst.a = outA;
}

/**
 * Sample icon color at normalized coordinates u, v in [-1, 1].
 * Motif: sleek ink-indigo rounded square containing a minimalist
 * VoidInput ("忘筌") V-creel calligraphic wave + luminous caret spark.
 */
function sampleIcon(u, v, pxScale) {
  const aa = pxScale * 1.1;
  const boxDist = sdRoundedBox(u, v, 0.88, 0.88, 0.36);
  const bgAlpha = 1 - smoothstep(-aa, aa, boxDist);
  if (bgAlpha <= 0) {
    return { r: 0, g: 0, b: 0, a: 0 };
  }

  // Deep ink-to-indigo diagonal gradient (#0e1529 -> #1e1b4b -> #3730a3)
  const diag = clamp((u * 0.55 + v * 0.65 + 1.0) * 0.5, 0, 1);
  let baseR = mix(15, 55, diag);
  let baseG = mix(23, 48, diag);
  let baseB = mix(42, 163, diag);

  // Subtle ambient indigo-cyan glow behind the glyph
  const glowDist = Math.hypot(u + 0.08, v + 0.08);
  const glow = Math.exp(-glowDist * glowDist * 2.8);
  baseR = mix(baseR, 99, glow * 0.28);
  baseG = mix(baseG, 102, glow * 0.34);
  baseB = mix(baseB, 241, glow * 0.42);

  const out = { r: baseR, g: baseG, b: baseB, a: bgAlpha };

  // Subtle inner rim highlight
  const rimBand = 1 - smoothstep(0, aa * 1.4, Math.abs(boxDist + 0.03));
  if (rimBand > 0) {
    const rimShade = clamp(0.5 - v * 0.45, 0.15, 0.85);
    alphaOver(out, 199, 210, 254, rimBand * 0.22 * rimShade * bgAlpha);
  }

  // Primary calligraphic "V / 筌" arc strokes in crisp porcelain white (#f8fafc)
  // Left descending stroke (bamboo creel arc)
  const dLeft = sdQuadBezier(u, v, -0.42, -0.34, -0.18, 0.14, 0.0, 0.44);
  // Right ascending stroke (open void sweep)
  const dRight = sdQuadBezier(u, v, 0.0, 0.44, 0.2, 0.12, 0.44, -0.34);
  // Subtle horizontal "fish-trap / 筌" cross-bridge bar
  const dBridge = sdQuadBezier(u, v, -0.27, -0.02, 0.0, 0.07, 0.25, -0.04);

  const strokeRadius = Math.max(0.082, pxScale * 0.72);
  const bridgeRadius = Math.max(0.056, pxScale * 0.52);

  const vDist = Math.min(dLeft, dRight) - strokeRadius;
  const vCov = 1 - smoothstep(-aa, aa, vDist);
  if (vCov > 0) {
    const grad = clamp((0.5 - v) * 0.7, 0, 1);
    alphaOver(
      out,
      mix(224, 248, grad),
      mix(231, 250, grad),
      mix(255, 252, grad),
      vCov * bgAlpha
    );
  }

  const bDist = dBridge - bridgeRadius;
  const bCov = 1 - smoothstep(-aa, aa, bDist);
  if (bCov > 0) {
    alphaOver(out, 165, 180, 252, bCov * 0.92 * bgAlpha);
  }

  // Radiant cyan-mint caret spark dot above the open apex (symbolizing zero-UI inline caret)
  const sparkDist = Math.hypot(u - 0.0, v + 0.34) - Math.max(0.095, pxScale * 0.8);
  const sparkCov = 1 - smoothstep(-aa, aa, sparkDist);
  if (sparkCov > 0) {
    alphaOver(out, 56, 189, 248, sparkCov * bgAlpha);
  }

  return out;
}

function renderIcon(size) {
  const rgba = Buffer.alloc(size * size * 4);
  const ss = size <= 32 ? 4 : 3; // supersampling grid per pixel
  const pxScale = 2 / size;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      let a = 0;
      const samples = ss * ss;

      for (let sy = 0; sy < ss; sy++) {
        for (let sx = 0; sx < ss; sx++) {
          const px = x + (sx + 0.5) / ss;
          const py = y + (sy + 0.5) / ss;
          const u = (px / size) * 2 - 1;
          const v = (py / size) * 2 - 1;
          const c = sampleIcon(u, v, pxScale);
          r += c.r * c.a;
          g += c.g * c.a;
          b += c.b * c.a;
          a += c.a;
        }
      }

      const idx = (y * size + x) * 4;
      const avgA = a / samples;
      if (avgA > 1e-6) {
        rgba[idx] = Math.round(clamp(r / a, 0, 255));
        rgba[idx + 1] = Math.round(clamp(g / a, 0, 255));
        rgba[idx + 2] = Math.round(clamp(b / a, 0, 255));
        rgba[idx + 3] = Math.round(clamp(avgA * 255, 0, 255));
      }
    }
  }

  return encodePngRgba(size, size, rgba);
}

mkdirSync(OUT_DIR, { recursive: true });
for (const size of SIZES) {
  const outPath = resolve(OUT_DIR, `icon${size}.png`);
  const png = renderIcon(size);
  writeFileSync(outPath, png);
  console.log(`Generated ${outPath} (${png.length} bytes)`);
}

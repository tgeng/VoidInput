import esbuild from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildAndroidLmBin } from './build-android-lm-bin.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');
const assetsDir = path.join(rootDir, 'android', 'app', 'src', 'main', 'assets');
const lexiconSrc = path.join(rootDir, 'src', 'data', 'lexicon.generated.json');
const lexiconDst = path.join(assetsDir, 'lexicon.json');
const lmBinDst = path.join(assetsDir, 'voidinput-lm.bin');
const bundleDst = path.join(assetsDir, 'voidinput-core.js');

fs.mkdirSync(assetsDir, { recursive: true });

if (!fs.existsSync(lexiconSrc)) {
  throw new Error(
    `Missing ${lexiconSrc}. Run "npm run build:dict" before building Android core assets.`
  );
}

await esbuild.build({
  entryPoints: [path.join(rootDir, 'src', 'android', 'engine-entry.ts')],
  bundle: true,
  format: 'iife',
  target: ['es2020'],
  minify: true,
  outfile: bundleDst,
  define: {
    'process.env.NODE_ENV': '"production"',
  },
});

// Strip bigramPack from Android's lexicon.json: Android reads all 6 N-gram tables via C++17 zero-copy mmap
// (`assets/voidinput-lm.bin`), eliminating ~5.6 MB of JSON parsing & QuickJS JS heap allocation on cold start.
const fullLexicon = JSON.parse(fs.readFileSync(lexiconSrc, 'utf8'));
delete fullLexicon.bigramPack;
fs.writeFileSync(lexiconDst, JSON.stringify(fullLexicon));

const lmRes = buildAndroidLmBin(path.join(rootDir, 'src', 'data', 'zh-bigram.tsv.gz'), lmBinDst);

const bundleSizeKb = (fs.statSync(bundleDst).size / 1024).toFixed(1);
const lexSizeMb = (fs.statSync(lexiconDst).size / (1024 * 1024)).toFixed(2);
const lmSizeMb = (lmRes.totalFileSize / (1024 * 1024)).toFixed(2);
console.log(
  `[build:android-core] Built ${path.relative(rootDir, bundleDst)} (${bundleSizeKb} KB) + ` +
    `lexicon.json (${lexSizeMb} MB, bigramPack stripped) + voidinput-lm.bin (${lmSizeMb} MB)`
);


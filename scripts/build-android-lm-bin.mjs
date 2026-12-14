import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const rootDir = path.resolve(__dirname, '..');

const MAGIC = Buffer.from('VILM', 'ascii');
const FORMAT_VERSION = 1;
const NUM_TABLES = 6;

function compareUtf8Bytes(a, b) {
  return Buffer.compare(a, b);
}

function parsePackedRow(raw) {
  /** @type {Array<[string, number]>} */
  const out = [];
  let itemStart = 0;
  const len = raw.length;
  while (itemStart < len) {
    let comma = raw.indexOf(',', itemStart);
    if (comma === -1) comma = len;
    const colon = raw.indexOf(':', itemStart);
    if (colon > itemStart && colon < comma) {
      const right = raw.slice(itemStart, colon);
      const tenths = parseInt(raw.slice(colon + 1, comma), 10);
      if (!Number.isNaN(tenths)) {
        out.push([right, Math.max(-32768, Math.min(32767, tenths))]);
      }
    }
    itemStart = comma + 1;
  }
  return out;
}

/**
 * Compile `src/data/zh-bigram.tsv.gz` into a deterministic, 4-byte-aligned, zero-copy `mmap`
 * binary language model (`android/app/src/main/assets/voidinput-lm.bin`).
 *
 * Binary layout (little-endian):
 *   Header (32 bytes):
 *     0..3:   "VILM"
 *     4..7:   uint32 version (= 1)
 *     8..11:  uint32 numTables (= 6)
 *     12..15: uint32 flags (= 0)
 *     16..19: uint32 stringPoolOffset
 *     20..23: uint32 stringPoolSize
 *     24..31: uint64 totalFileSize
 *   TableDescriptor[6] (6 * 24 = 144 bytes, starting at offset 32):
 *     0..3:   uint32 groupsOffset   (array of groupCount + 1 GroupRecords; last is sentinel)
 *     4..7:   uint32 groupCount
 *     8..11:  uint32 rightsOffset   (array of rightCount RightRecords)
 *     12..15: uint32 rightCount
 *     16..19: uint32 reserved0
 *     20..23: uint32 reserved1
 *   GroupRecord (12 bytes, sorted by UTF-8 byte order of left):
 *     0..3:   uint32 leftOffset     (relative to stringPoolOffset)
 *     4..5:   uint16 leftLen
 *     6..7:   uint16 pad
 *     8..11:  uint32 rightStart     (index into table's RightRecord array)
 *   RightRecord (8 bytes, sorted by UTF-8 byte order of right within each group):
 *     0..3:   uint32 rightOffset    (relative to stringPoolOffset)
 *     4..5:   uint16 rightLen
 *     6..7:   int16  scoreTenths    (exact tenths; float score = scoreTenths * 0.1)
 *   StringPool:
 *     Deduplicated UTF-8 byte pool shared across all 6 tables.
 */
export function buildAndroidLmBin(
  bigramGzPath = path.join(rootDir, 'src', 'data', 'zh-bigram.tsv.gz'),
  outBinPath = path.join(rootDir, 'android', 'app', 'src', 'main', 'assets', 'voidinput-lm.bin')
) {
  if (!fs.existsSync(bigramGzPath)) {
    throw new Error(`Missing ${bigramGzPath}`);
  }
  const pack = zlib.gunzipSync(fs.readFileSync(bigramGzPath)).toString('utf8');

  /** @type {Array<Map<string, Map<string, number>>>} */
  const tables = Array.from({ length: NUM_TABLES }, () => new Map());

  let section = 0;
  let pos = 0;
  const len = pack.length;
  while (pos < len) {
    let nl = pack.indexOf('\n', pos);
    if (nl === -1) nl = len;
    if (nl - pos === 1 && pack.charCodeAt(pos) === 1) {
      section++;
      pos = nl + 1;
      continue;
    }
    if (section === 2) {
      if (nl > pos) {
        const items = parsePackedRow(pack.slice(pos, nl));
        const t = tables[2];
        for (const [ch, tenths] of items) {
          let inner = t.get(ch);
          if (!inner) {
            inner = new Map();
            t.set(ch, inner);
          }
          inner.set('', tenths);
        }
      }
    } else if (section >= 0 && section < NUM_TABLES) {
      const tab = pack.indexOf('\t', pos);
      if (tab > pos && tab < nl) {
        const left = pack.slice(pos, tab);
        const items = parsePackedRow(pack.slice(tab + 1, nl));
        if (items.length > 0) {
          const t = tables[section];
          let inner = t.get(left);
          if (!inner) {
            inner = new Map();
            t.set(left, inner);
          }
          for (const [right, tenths] of items) {
            inner.set(right, tenths);
          }
        }
      }
    }
    pos = nl + 1;
  }

  // Build deduplicated UTF-8 string pool
  /** @type {Map<string, { offset: number, len: number }>} */
  const stringPoolIndex = new Map();
  /** @type {Buffer[]} */
  const stringChunks = [];
  let stringPoolSize = 0;

  const internString = (str) => {
    const existing = stringPoolIndex.get(str);
    if (existing) return existing;
    const buf = Buffer.from(str, 'utf8');
    if (buf.length > 65535) {
      throw new Error(`String exceeds uint16 UTF-8 length: ${str.slice(0, 32)}`);
    }
    const entry = { offset: stringPoolSize, len: buf.length };
    stringPoolIndex.set(str, entry);
    if (buf.length > 0) {
      stringChunks.push(buf);
      stringPoolSize += buf.length;
    }
    return entry;
  };

  // Pre-intern empty string at offset 0
  internString('');

  /** @type {Array<{ groups: Array<{ leftOffset: number, leftLen: number, rightStart: number }>, rights: Array<{ rightOffset: number, rightLen: number, scoreTenths: number }> }>} */
  const compiledTables = [];

  for (let ti = 0; ti < NUM_TABLES; ti++) {
    const rawTable = tables[ti];
    const sortedLefts = [...rawTable.keys()]
      .map((s) => ({ str: s, buf: Buffer.from(s, 'utf8') }))
      .sort((a, b) => compareUtf8Bytes(a.buf, b.buf));

    const groups = [];
    const rights = [];

    for (const leftObj of sortedLefts) {
      const leftInterned = internString(leftObj.str);
      const rightStart = rights.length;
      const inner = rawTable.get(leftObj.str);
      const sortedRights = [...inner.entries()]
        .map(([r, tenths]) => ({ str: r, buf: Buffer.from(r, 'utf8'), tenths }))
        .sort((a, b) => compareUtf8Bytes(a.buf, b.buf));

      for (const rObj of sortedRights) {
        const rightInterned = internString(rObj.str);
        rights.push({
          rightOffset: rightInterned.offset,
          rightLen: rightInterned.len,
          scoreTenths: rObj.tenths,
        });
      }

      groups.push({
        leftOffset: leftInterned.offset,
        leftLen: leftInterned.len,
        rightStart,
      });
    }

    compiledTables.push({ groups, rights });
  }

  const HEADER_SIZE = 32;
  const DESC_SIZE = 24;
  const GROUP_REC_SIZE = 12;
  const RIGHT_REC_SIZE = 8;

  let cursor = HEADER_SIZE + NUM_TABLES * DESC_SIZE;
  const align8 = (n) => (n + 7) & ~7;
  cursor = align8(cursor);

  const descriptors = [];
  for (let ti = 0; ti < NUM_TABLES; ti++) {
    const ct = compiledTables[ti];
    const groupsOffset = cursor;
    cursor += (ct.groups.length + 1) * GROUP_REC_SIZE; // +1 sentinel
    cursor = align8(cursor);
    const rightsOffset = cursor;
    cursor += ct.rights.length * RIGHT_REC_SIZE;
    cursor = align8(cursor);
    descriptors.push({
      groupsOffset,
      groupCount: ct.groups.length,
      rightsOffset,
      rightCount: ct.rights.length,
    });
  }

  const stringPoolOffset = align8(cursor);
  const totalFileSize = align8(stringPoolOffset + stringPoolSize);

  const outBuf = Buffer.alloc(totalFileSize);
  // Header
  MAGIC.copy(outBuf, 0);
  outBuf.writeUInt32LE(FORMAT_VERSION, 4);
  outBuf.writeUInt32LE(NUM_TABLES, 8);
  outBuf.writeUInt32LE(0, 12);
  outBuf.writeUInt32LE(stringPoolOffset, 16);
  outBuf.writeUInt32LE(stringPoolSize, 20);
  outBuf.writeBigUInt64LE(BigInt(totalFileSize), 24);

  // Descriptors + Table bodies
  for (let ti = 0; ti < NUM_TABLES; ti++) {
    const d = descriptors[ti];
    const ct = compiledTables[ti];
    const descOff = HEADER_SIZE + ti * DESC_SIZE;
    outBuf.writeUInt32LE(d.groupsOffset, descOff);
    outBuf.writeUInt32LE(d.groupCount, descOff + 4);
    outBuf.writeUInt32LE(d.rightsOffset, descOff + 8);
    outBuf.writeUInt32LE(d.rightCount, descOff + 12);
    outBuf.writeUInt32LE(0, descOff + 16);
    outBuf.writeUInt32LE(0, descOff + 20);

    for (let gi = 0; gi < ct.groups.length; gi++) {
      const g = ct.groups[gi];
      const off = d.groupsOffset + gi * GROUP_REC_SIZE;
      outBuf.writeUInt32LE(g.leftOffset, off);
      outBuf.writeUInt16LE(g.leftLen, off + 4);
      outBuf.writeUInt16LE(0, off + 6);
      outBuf.writeUInt32LE(g.rightStart, off + 8);
    }
    // Sentinel group record marking end of last group's rights slice
    const sentOff = d.groupsOffset + ct.groups.length * GROUP_REC_SIZE;
    outBuf.writeUInt32LE(0, sentOff);
    outBuf.writeUInt16LE(0, sentOff + 4);
    outBuf.writeUInt16LE(0, sentOff + 6);
    outBuf.writeUInt32LE(ct.rights.length, sentOff + 8);

    for (let ri = 0; ri < ct.rights.length; ri++) {
      const r = ct.rights[ri];
      const off = d.rightsOffset + ri * RIGHT_REC_SIZE;
      outBuf.writeUInt32LE(r.rightOffset, off);
      outBuf.writeUInt16LE(r.rightLen, off + 4);
      outBuf.writeInt16LE(r.scoreTenths, off + 6);
    }
  }

  // String pool
  let poolCursor = stringPoolOffset;
  for (const chunk of stringChunks) {
    chunk.copy(outBuf, poolCursor);
    poolCursor += chunk.length;
  }

  // Self-verify binary search parity against JS source tables
  verifyBinaryLm(outBuf, tables);

  fs.mkdirSync(path.dirname(outBinPath), { recursive: true });
  fs.writeFileSync(outBinPath, outBuf);

  const mb = (totalFileSize / (1024 * 1024)).toFixed(2);
  const poolKb = (stringPoolSize / 1024).toFixed(1);
  console.log(
    `[build:android-lm-bin] Wrote ${path.relative(rootDir, outBinPath)} (${mb} MB, stringPool=${poolKb} KB, uniqueStrings=${stringPoolIndex.size}): ` +
      descriptors.map((d, i) => `T${i}=${d.groupCount}g/${d.rightCount}e`).join(' ')
  );
  return { outBinPath, totalFileSize, descriptors };
}

/** Reference binary-search reader identical to C++ `voidinput_lm_jni.cpp` for build-time parity verification. */
export function lookupBinaryLm(buf, tableId, left, right) {
  if (tableId < 0 || tableId >= NUM_TABLES) return undefined;
  const stringPoolOffset = buf.readUInt32LE(16);
  const descOff = 32 + tableId * 24;
  const groupsOffset = buf.readUInt32LE(descOff);
  const groupCount = buf.readUInt32LE(descOff + 4);
  const rightsOffset = buf.readUInt32LE(descOff + 8);
  if (groupCount === 0) return undefined;

  const leftNeedle = Buffer.from(left, 'utf8');
  let lo = 0;
  let hi = groupCount - 1;
  let foundGroup = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const gOff = groupsOffset + mid * 12;
    const lOff = buf.readUInt32LE(gOff);
    const lLen = buf.readUInt16LE(gOff + 4);
    const slice = buf.subarray(stringPoolOffset + lOff, stringPoolOffset + lOff + lLen);
    const cmp = Buffer.compare(slice, leftNeedle);
    if (cmp === 0) {
      foundGroup = mid;
      break;
    }
    if (cmp < 0) lo = mid + 1;
    else hi = mid - 1;
  }
  if (foundGroup < 0) return undefined;

  const rStart = buf.readUInt32LE(groupsOffset + foundGroup * 12 + 8);
  const rEnd = buf.readUInt32LE(groupsOffset + (foundGroup + 1) * 12 + 8);
  if (rStart >= rEnd) return undefined;

  const rightNeedle = Buffer.from(right, 'utf8');
  lo = rStart;
  hi = rEnd - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const rOff = rightsOffset + mid * 8;
    const sOff = buf.readUInt32LE(rOff);
    const sLen = buf.readUInt16LE(rOff + 4);
    const slice = buf.subarray(stringPoolOffset + sOff, stringPoolOffset + sOff + sLen);
    const cmp = Buffer.compare(slice, rightNeedle);
    if (cmp === 0) {
      return buf.readInt16LE(rOff + 6) * 0.1;
    }
    if (cmp < 0) lo = mid + 1;
    else hi = mid - 1;
  }
  return undefined;
}

function verifyBinaryLm(buf, tables) {
  let checked = 0;
  for (let ti = 0; ti < NUM_TABLES; ti++) {
    const t = tables[ti];
    let gStep = 0;
    for (const [left, inner] of t.entries()) {
      // Sample evenly across every table (all BOS1 entries + ~100 per larger table)
      if (t.size > 150 && gStep++ % Math.max(1, Math.floor(t.size / 80)) !== 0) continue;
      let rStep = 0;
      for (const [right, tenths] of inner.entries()) {
        if (inner.size > 5 && rStep++ % Math.max(1, Math.floor(inner.size / 3)) !== 0) continue;
        const got = lookupBinaryLm(buf, ti, left, right);
        const expected = tenths * 0.1;
        if (got === undefined || Math.abs(got - expected) > 1e-6) {
          throw new Error(
            `Binary LM parity mismatch in table ${ti} (${left} -> ${right}): got=${got}, expected=${expected}`
          );
        }
        checked++;
      }
    }
    // Verify miss returns undefined
    if (lookupBinaryLm(buf, ti, '__nonexistent_left__', '__nonexistent_right__') !== undefined) {
      throw new Error(`Binary LM false-positive hit in table ${ti}`);
    }
  }
  if (checked < 200) {
    throw new Error(`Binary LM verification checked too few samples (${checked})`);
  }
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  buildAndroidLmBin();
}

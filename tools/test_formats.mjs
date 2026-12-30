// Every fixture is the same synthetic scan saved another way (tools/make_fixtures.py), so every one
// must open to the same voxels, the right way round, with the right spacing.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { inflateSync } from "node:zlib";
import { createRequire } from "node:module";
import { readScan, readXray, levelGrays, reorient, kindOf } from "../web/formats.mjs";
import { dicom } from "./dicom_file.cjs";

globalThis.require = createRequire(import.meta.url); globalThis.__dirname = "."; // what the WebAssembly decoders expect in Node
const { shape, spacing, volume, cases } = JSON.parse(readFileSync(new URL("./fixtures/formats.json", import.meta.url)));
const raw = inflateSync(Buffer.from(volume, "base64")), expected = new Int16Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
const files = (name) => [{ name: "export.zip", bytes: async () => new Uint8Array(Buffer.from(cases[name], "base64")) }];

for (const name of Object.keys(cases)) test(`opens ${name}`, async () => {
  const scan = await readScan(files(name));
  assert.deepEqual(scan.meta.shape, shape); scan.meta.spacing_mm.forEach((s, a) => assert.ok(Math.abs(s - spacing[a]) < 1e-4, `${scan.meta.spacing_mm}`));
  let worst = 0; const want = name.startsWith("12 bits") ? expected.map((v) => Math.floor(v / 2) * 2) : expected;
  for (let p = 0; p < want.length; p++) worst = Math.max(worst, Math.abs(scan.volume[p] - want[p]));
  assert.equal(worst, 0, "every voxel in place");
});

test("says what's wrong when a scan can't be opened", async () => {
  const one = (name, bytes) => [{ name, bytes: async () => bytes }];
  await assert.rejects(readScan(one("notes.zip", new Uint8Array([0x50, 0x4b, 3, 4, 0]))), /zip is damaged/);
  await assert.rejects(readScan(one("case.xstd", new Uint8Array(900).fill(77))), /Export it as DICOM/);
  assert.equal(kindOf(new Uint8Array(400)), null);
});

test("scanner grays are levelled only when air and tissue are off", () => {
  let seed = 5; const noise = () => (seed = seed * 16807 % 2147483647) / 2147483647 * 60 - 30;
  const make = (air, tissue, bone) => Int16Array.from({ length: 60000 }, (_, i) => (i % 10 < 4 ? air : i % 10 < 9 ? tissue : bone) + noise());
  const good = make(-1000, 30, 1400), before = good.slice(); assert.equal(levelGrays(good), null); assert.deepEqual(good, before);
  // Lungs, or the soft edge of a scan, aren't air when the real air is there too.
  const chest = Int16Array.from({ length: 60000 }, (_, i) => i % 10 < 4 ? -1000 : (i % 10 < 6 ? -750 : i % 10 < 9 ? 20 : 900) + noise()); assert.equal(levelGrays(chest), null);
  const padded = Int16Array.from({ length: 60000 }, (_, i) => i % 10 < 1 ? -8192 : (i % 10 < 6 ? -1000 : i % 10 < 9 ? 20 : 900) + noise()); assert.equal(levelGrays(padded), null);
  const off = make(50, 900, 2300); levelGrays(off);
  assert.ok(Math.abs(off[0] + 1000) < 60 && Math.abs(off[5]) < 60 && off[9] > 1400, `${off[0]} ${off[5]} ${off[9]}`);
});

test("reorient swaps and flips axes to z up, y back, x left", () => {
  const { volume: out, shape: s, spacing: d } = reorient(Int16Array.from([0, 1, 2, 3, 4, 5]), [1, 2, 3], [3, 2, 1], [[0, 0, 1], [1, 0, 0], [0, -1, 0]]);
  assert.deepEqual(s, [1, 3, 2]); assert.deepEqual(d, [3, 1, 2]); assert.deepEqual([...out], [2, 5, 1, 4, 0, 3]);
});

// n slices of 20x20 whose gray says which slice it is; change(i) overrides header fields.
const pile = (n, change = () => ({}), name = "slice") => Array.from({ length: n }, (_, i) => {
  const bytes = new Uint8Array(dicom({ width: 20, height: 20, gray: Array.from({ length: 400 }, (_, p) => p < 200 ? 0 : 1000 + i), intercept: -1000, spacing: [0.3, 0.3], thickness: 0.4, axes: [1, 0, 0, 0, 1, 0], position: [0, 0, i * 0.4], number: i + 1, ...change(i) }));
  return { name: `${name}${String(i).padStart(3, "0")}`, bytes: async () => bytes };
});
const order = (scan) => Array.from({ length: scan.meta.shape[0] }, (_, k) => scan.volume[k * 400 + 399]);
const rising = (n) => Array.from({ length: n }, (_, i) => i);

test("the scan is found among films, screenshots and stray files", async () => {
  const shots = pile(30, () => ({ modality: "OT", series: "1.9", spacing: undefined, axes: undefined, position: undefined }), "shot"), films = pile(18, () => ({ modality: "IO", series: "1.8" }), "film"), junk = [{ name: "readme", bytes: async () => new Uint8Array(500).fill(65) }];
  const scan = await readScan([...shots, ...films, ...junk, ...pile(14)]); assert.deepEqual(scan.meta.shape, [14, 20, 20]); assert.deepEqual(order(scan), rising(14)); assert.deepEqual(scan.notes, []);
  await assert.rejects(readScan(films), (e) => e.xray && e.many); await assert.rejects(readScan(films.slice(0, 1)), (e) => e.xray && !e.many);
});

test("slices are ordered without trusting repeated or missing positions", async () => {
  const same = await readScan(pile(12, () => ({ position: [0, 0, 0] }))); assert.deepEqual(order(same), rising(12)); assert.match(same.notes.join(), /which way is up/);
  const located = await readScan(pile(12, (i) => ({ position: undefined, number: 12 - i, location: i * 0.4 }))); assert.deepEqual(order(located), rising(12), "location before file number"); assert.deepEqual(located.meta.spacing_mm, [0.4, 0.3, 0.3]);
  const doubled = await readScan([...pile(12), ...pile(3, (i) => ({ number: 40 + i }), "again")]); assert.equal(doubled.meta.shape[0], 12, "repeated slices count once");
});

test("grays survive odd number ranges", async () => {
  // Raw 16-bit values above what Int16 holds: air 10000, tissue 40000, bone 60000.
  const wide = await readScan(pile(12, () => ({ intercept: 0, gray: Array.from({ length: 400 }, (_, p) => (p % 10 < 4 ? 10000 : p % 10 < 9 ? 40000 : 60000) + p % 7) })));
  const [air, tissue, bone] = [0, 5, 9].map((p) => wide.volume[p]); assert.ok(Math.abs(air + 1000) < 40 && Math.abs(tissue) < 40 && bone > 500, `${air} ${tissue} ${bone}`);
  const signed = await readScan(pile(12, (i) => ({ intercept: 0, stored: 12, signed: true, gray: Array.from({ length: 400 }, (_, p) => p < 200 ? -1000 : i) }))); assert.deepEqual([signed.volume[0], ...order(signed)], [-1000, ...rising(12)]);
  const crop = Int16Array.from({ length: 60000 }, (_, i) => (i % 10 < 7 ? 50 : 500) + i % 13), kept = crop.slice(); assert.equal(levelGrays(crop, true), null); assert.deepEqual(crop, kept, "a crop of the jaw without air");
});

test("a damaged file gives a plain message", async () => {
  const [{ bytes }] = pile(1), cut = (await bytes()).slice(0, 330); await assert.rejects(readXray(cut), /damaged|no image/); await assert.rejects(readScan([{ name: "a.dcm", bytes: async () => cut }]), (e) => e instanceof Error && !/object/i.test(e.message));
  const some = pile(24); some[5].bytes = async () => cut; const scan = await readScan(some); assert.match(scan.notes.join(), /couldn't be read|missing/);
});

import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { gzipSync } from "node:zlib";
import { MODELS, modelGrid, tileStarts, tileOwners, edgeFlush, unflipYX, numberingWarning, pulpRegion, CLASS_TO_LABEL, universal } from "../web/autoseg.mjs";
import { buildAnatomy, dropStrays, joinCrowns, cleanTooth, joinCanal, packLabels, pulpProbability, fieldSampler } from "../web/anatomy.mjs";
import { sectionOutlines, planeSection, obliqueSection } from "../web/sections.mjs";
import { toothLength, canalGap, cheekSide } from "../web/measure.mjs";
import { planNetwork, readOnnx } from "../web/unet-gpu.mjs";
import { decodeTiff, normalise, readingPlan, isPanoramic, sizeFrom, fits, content, preshrink, onTeeth, settle, absorb, atRoots, regions } from "../web/xray/image.mjs";
import { shapeOf, contours, area } from "../web/xray/shape.mjs";
import { VIEW, overview, together, findTeeth, numbersAt, spell, withRoots } from "../web/xray/numbers.mjs";
import { encodeResults, decodeResults, looksLikeResults } from "../web/results-file.mjs";
import { pointToIndices, archFrame, planeCrossings, panoramicTrace, archFromTeeth } from "../web/slice-math.mjs";

test("model grids match the reference nnU-Net runs for a 651x541x541, 0.15 mm scan", () => {
  const spacing = [0.15, 0.15, 0.15], shape = [651, 541, 541];
  assert.deepEqual(modelGrid(MODELS.teeth, shape, spacing).map((g) => g.size), [196, 163, 163]);
  assert.deepEqual(modelGrid(MODELS.pulp, shape, spacing).map((g) => g.size), [326, 270, 270]);
  const [teethZ] = modelGrid(MODELS.teeth, shape, spacing);
  assert.equal(teethZ.source[3], 10); assert.equal(teethZ.lookup[650], 195);
});

test("tiles follow nnU-Net's sliding window and each voxel belongs to the nearest tile centre", () => {
  assert.deepEqual(tileStarts(196, 64, 0.5), [0, 26, 53, 79, 106, 132]);
  assert.deepEqual(tileStarts(163, 160, 0.5), [0, 3]);
  assert.deepEqual(tileStarts(326, 80, 1), [0, 62, 123, 185, 246]);
  assert.deepEqual(tileStarts(50, 64, 0.5), [0]);
  assert.deepEqual(tileStarts(163, 160, 0.5, 8), [0, 3], "both edges kept by default");
  assert.deepEqual(tileStarts(163, 160, 0.5, 8, "high"), [3]);
  assert.deepEqual(tileStarts(163, 160, 0.5, 8, "low"), [0]);
  assert.deepEqual(tileStarts(180, 160, 0.5, 8, "high"), [0, 20], "too much left over to drop an edge");
  assert.deepEqual([...tileOwners(163, 160, [3])].slice(0, 4), [-1, -1, -1, 0]);
  const owners = tileOwners(163, 160, [0, 3]);
  assert.equal(owners[0], 0); assert.equal(owners[81], 0); assert.equal(owners[82], 1); assert.equal(owners[162], 1);
});

test("numbering check flags mirrored or upside-down tooth positions", () => {
  const tooth = (universal, z, x) => ({ universal, crop: { origin_zyx: [z, 0, x], shape: [10, 10, 10] } });
  assert.equal(numberingWarning([tooth(3, 100, 10), tooth(14, 100, 90), tooth(30, 50, 10), tooth(19, 50, 90)]), "");
  assert.match(numberingWarning([tooth(3, 100, 90), tooth(14, 100, 10)]), /mirrored/);
  assert.match(numberingWarning([tooth(3, 10, 10), tooth(30, 90, 10)]), /swapped/);
});

test("model classes map to Universal tooth numbers, pulp and canals", () => {
  assert.equal(universal(47), 31); assert.equal(universal(18), 1); assert.equal(universal(38), 17); assert.equal(universal(41), 25);
  assert.equal(CLASS_TO_LABEL[41], 31); assert.equal(CLASS_TO_LABEL[41 + 35], 31);
  assert.equal(CLASS_TO_LABEL[3], 240); assert.equal(CLASS_TO_LABEL[4], 241); assert.equal(CLASS_TO_LABEL[1], 0);
  assert.deepEqual([...unflipYX(Uint8Array.from([1, 2, 3, 4, 5, 6]), [1, 2, 3])], [6, 5, 4, 3, 2, 1]);
});

test("an exported canal pierces the cross-section where it crosses the arch normal plane", () => {
  const frame = archFrame([[0, 0], [100, 0]], 101);
  const hits = planeCrossings([[20, 5, 30], [40, 5, 50]], frame, 30, 20);
  assert.equal(hits.length, 1);
  assert.ok(Math.abs(Math.abs(hits[0].offset) - 5) < 1e-9 && Math.abs(hits[0].z - 40) < 1e-9);
  assert.equal(planeCrossings([[20, 50, 30], [40, 50, 50]], frame, 30, 20).length, 0);
  const runs = panoramicTrace([[10, 3, 30], [90, 3, 30]], frame, 10);
  assert.equal(runs.length, 1); assert.ok(runs[0][0][0] >= 9 && runs[0].at(-1)[0] <= 91);
});

test("every local script/style reference carries the same cache version", async () => {
  const { readFile, readdir } = await import("node:fs/promises");
  const files = ["", "xray/"].map(async (folder) => (await readdir(new URL(`../web/${folder}`, import.meta.url))).filter((f) => /\.(m?js|html)$/.test(f)).map((f) => folder + f));
  const versions = new Set(), unversioned = [];
  for (const file of (await Promise.all(files)).flat()) {
    const text = await readFile(new URL(`../web/${file}`, import.meta.url), "utf8");
    for (const [, url, v] of text.matchAll(/(?:from |import\(|new Worker\(|href=|src=)["'](\.\.?\/[^"']+?\.(?:m?js|css))(?:\?v=([\w.-]+))?["']/g)) if (!v) unversioned.push(`${file}: ${url}`);
    for (const [, v] of text.matchAll(/["']\.\.?\/[^"']+\.(?:m?js|css)\?v=([\w.-]+)["']/g)) versions.add(v);
  }
  assert.deepEqual(unversioned, []);
  assert.equal(versions.size, 1);
});

test("results files round-trip, reject damage and still open the older label-only version", async () => {
  const teeth = Uint32Array.from({ length: 60 }, (_, i) => (i | (i + 1) << 8 | 200 << 16 | 55 << 24) >>> 0), pulp = Uint8Array.from({ length: 24 }, (_, i) => i * 10);
  const fingerprint = "a".repeat(64), shape = [8, 8, 8], spacing = [0.15, 0.15, 0.15];
  const blob = await encodeResults({ fingerprint, shape, spacing, models: {}, teeth, teethShape: [3, 4, 5], pulp, pulpShape: [2, 3, 4] });
  const file = new File([blob], "x teeth.dentalct");
  assert.ok(await looksLikeResults(file));
  const back = await decodeResults(file);
  assert.equal(back.fingerprint, fingerprint);
  assert.deepEqual([...back.teeth], [...teeth]); assert.deepEqual([...back.pulp], [...pulp]);
  await assert.rejects(decodeResults(new File([(await blob.arrayBuffer()).slice(0, blob.size - 9)], "bad.dentalct")));
  await assert.rejects(decodeResults(new File([new Uint8Array([0x1f, 0x8b, 1, 2])], "junk.dentalct")), /not a DentalCT results file/);
  assert.equal(await looksLikeResults(new File([new Uint8Array([0x50, 0x4b, 3, 4])], "scan.zip")), false);
  assert.ok(await looksLikeResults(new File([blob], "renamed.bin"))); assert.equal(await looksLikeResults(new File([gzipSync(Buffer.alloc(200000, 7))], "scan.nii.gz")), false);

  const header = Buffer.from(JSON.stringify({ schema: "dentalct-results", version: 1, created: "2026-11-09", scan: { fingerprint, shape, spacing_mm: spacing }, models: {}, teeth: { shape: [1, 1, 3] }, pulp: { shape: [1, 1, 2] } }));
  const size = Buffer.alloc(4); size.writeUInt32LE(header.length);
  const old = await decodeResults(new File([gzipSync(Buffer.concat([Buffer.from("DCTR"), size, header, Buffer.from([0, 41, 3]), Buffer.from([0, 1])]))], "old.dentalct"));
  assert.deepEqual([...old.teeth].map((v) => [v & 255, v >>> 16 & 255]), [[0, 255], [41, 255], [3, 255]]); assert.deepEqual([...old.pulp], [0, 255]);
});

test("pulp runs only on the teeth's bounding box plus a margin", () => {
  const shape = [651, 541, 541], spacing = [0.15, 0.15, 0.15];
  const grid = modelGrid(MODELS.teeth, shape, spacing).map((g) => g.size), teeth = new Uint8Array(grid.reduce((a, b) => a * b));
  teeth[(100 * grid[1] + 50) * grid[2] + 60] = 41; teeth[(120 * grid[1] + 90) * grid[2] + 100] = 12;
  const region = pulpRegion(teeth, shape, spacing), pulp = modelGrid(MODELS.pulp, shape, spacing).map((g) => g.size);
  // Teeth z 100..120 at 0.5 mm -> about 166..201 at 0.3 mm, minus/plus the 10-voxel margin.
  assert.ok(region.origin[0] >= 150 && region.origin[0] <= 157, `z from ${region.origin[0]}`);
  assert.ok(region.origin[0] + region.size[0] >= 211 && region.origin[0] + region.size[0] <= 218);
  region.origin.forEach((o, a) => assert.ok(o >= 0 && o + region.size[a] <= pulp[a]));
  assert.equal(pulpRegion(new Uint8Array(teeth.length), shape, spacing), null);
});

test("only an edge without bone or teeth may lose its tile", () => {
  const shape = [4, 20, 20], input = new Float32Array(1600).fill(-1);
  for (let k = 0; k < 4; k++) for (let i = 0; i < 20; i++) {
    for (const j of [17, 18, 19]) input[(k * 20 + j) * 20 + i] = 3;   // dense at the high-y edge only
    if (i > 5 && i < 15) for (const x of [0, 1, 2, 17, 18, 19]) input[(k * 20 + i) * 20 + x] = 3;  // both x edges
  }
  for (let j = 6; j < 14; j++) for (let i = 6; i < 14; i++) input[(2 * 20 + j) * 20 + i] = 3;  // dense centre
  assert.deepEqual(edgeFlush(input, shape, null, [4, 16, 16], 8, 3), [null, "high", null]);
});

test("a tooth keeps its main piece, loses crumbs and has its pulp chamber filled", () => {
  const shape = [9, 9, 9], at = (k, j, i) => (k * 9 + j) * 9 + i, mask = new Uint8Array(729);
  for (let k = 1; k < 7; k++) for (let j = 1; j < 7; j++) for (let i = 1; i < 7; i++) mask[at(k, j, i)] = 1;
  mask[at(3, 3, 3)] = 0; mask[at(8, 8, 8)] = 1;
  const clean = cleanTooth(mask, shape);
  assert.equal(clean.mask[at(3, 3, 3)], 1, "enclosed hole filled"); assert.equal(clean.mask[at(8, 8, 8)], 0, "crumb removed");
  assert.equal(clean.count, 216); assert.deepEqual(clean.removed, [at(8, 8, 8)]);
});

test("teeth and canal pieces up in the skull are dropped, lone teeth in the jaw are not", () => {
  const shape = [120, 20, 80], labels = new Uint8Array(120 * 1600), block = (k, i, c) => { for (let a = 0; a < 8; a++) for (let b = 0; b < 8; b++) for (let d = 0; d < 8; d++) labels[((k + a) * 20 + 6 + b) * 80 + i + d] = c; };
  block(20, 5, 41); block(20, 15, 40); block(20, 68, 33); block(100, 5, 18); // two molars, one 22 mm+ away in the same jaw, one 40 mm up
  const packed = packLabels(labels), { teeth, level } = dropStrays(packed, shape, 0.5), at = (k, i) => teeth[(k * 20 + 10) * 80 + i] & 255;
  assert.deepEqual([at(24, 8), at(24, 18), at(24, 70), at(104, 8)], [41, 40, 33, 0]); assert.ok(Math.abs(level - 23.5) < 1); assert.equal(packed[(104 * 20 + 10) * 80 + 8] & 255, 18, "the saved result stays as predicted");
  const chance = new Uint8Array(100 * 60); chance.fill(200, 10 * 60, 11 * 60); chance.fill(200, 90 * 60, 91 * 60);
  const canal = joinCanal(chance, [100, 1, 60], { highest: 50 }); assert.ok(canal[10 * 60 + 5]); assert.ok(!canal[90 * 60 + 5]);
});

test("a metal crown joins the tooth under it, not the one it bites on, and an implant stays apart", () => {
  const shape = [84, 30, 100], [Z, Y, X] = shape, CROWN = 9, cls = (u) => CLASS_TO_LABEL.indexOf(u), mouth = (natural) => {
    const labels = new Uint8Array(Z * Y * X), post = (c, x, z0, z1, r) => { for (let k = z0; k < z1; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++) if (Math.hypot(j - 15, i - x) <= r) labels[(k * Y + j) * X + i] = c; };
    for (const [n, x] of [10, 26, 42, 58, 74, 90].entries()) if (natural || n === 2) { if (n !== 2) post(cls(4 + n), x, 43, 72, 6); post(cls(29 - n), x, 12, 43, 6); } // #4 to #9 over #29 to #24
    post(cls(6), 42, 56, 82, 4); post(CROWN, 42, 43, 56, 6); if (natural) post(CROWN, 90, 12, 43, 6); return packLabels(labels);
  }, count = (packed, test) => packed.reduce((n, v, p) => n + (test(v & 255, Math.floor(p / (Y * X)), p % X) ? 1 : 0), 0);
  const packed = mouth(true), joined = joinCrowns(packed, shape, 0.5), crown = count(packed, (c, k) => c === CROWN && k >= 43); assert.ok(crown > 1000);
  assert.equal(count(joined, (c, k, i) => c === cls(6)), count(packed, (c) => c === cls(6)) + crown, "all of the crown"); assert.equal(count(joined, (c) => c === cls(27)), count(packed, (c) => c === cls(27)), "none for the tooth below");
  assert.equal(count(joined, (c, k) => c === CROWN && k < 43), count(packed, (c, k) => c === CROWN && k < 43), "the implant"); assert.equal(count(packed, (c, k) => c === CROWN && k >= 43), crown, "the saved result stays as predicted");
  const alone = mouth(false); assert.deepEqual(joinCrowns(alone, shape, 0.5), alone, "without natural teeth nearby it isn't clear where the jaws meet");
});

test("a canal is joined through a faint stretch but not extended from faint voxels alone", () => {
  const shape = [1, 3, 60], chance = new Uint8Array(180);
  for (let i = 0; i < 50; i++) chance[i] = i > 20 && i < 26 ? 30 : 200;
  for (let i = 0; i < 60; i++) chance[120 + i] = 30;
  const mask = joinCanal(chance, shape);
  assert.ok(mask.subarray(0, 50).every(Boolean)); assert.ok(!mask.subarray(120).some(Boolean));
});

// A 0.5 mm scan with one lower molar (class 41 = #31), a crumb of another tooth, and a canal.
async function sample(fov = null) {
  const spacing = [0.5, 0.5, 0.5], shape = [40, 30, 30], labels = new Uint8Array(36000), at = (k, j, i) => (k * 30 + j) * 30 + i;
  for (let k = 14; k < 34; k++) for (let j = 8; j < 18; j++) for (let i = 8; i < 18; i++) labels[at(k, j, i)] = 41;
  for (let i = 0; i < 3; i++) labels[at(38, 28, 24 + i)] = 40;
  for (let j = 2; j < 28; j++) for (let k = 5; k < 8; k++) for (let i = 11; i < 14; i++) labels[at(k, j, i)] = 4;
  const grid = modelGrid(MODELS.pulp, shape, spacing), size = grid.map((g) => g.size), pulp = new Uint8Array(size.reduce((a, b) => a * b));
  const mark = (k, j, i) => { pulp[(grid[0].lookup[k] * size[1] + grid[1].lookup[j]) * size[2] + grid[2].lookup[i]] = 255; };
  mark(20, 12, 12); mark(2, 28, 28);
  return { shape, spacing, anatomy: await buildAnatomy({ shape, spacing, teeth: packLabels(labels), pulp, fov }), grid, size };
}

test("anatomy: numbered teeth without crumbs, pulp only near teeth, and measurements in mm", async () => {
  const { anatomy, spacing, grid, size } = await sample();
  assert.deepEqual(anatomy.teeth.map((t) => t.universal), [31]);
  assert.equal(anatomy.tooth(31).name, "#31 · lower right second molar"); assert.equal(anatomy.toothAt(20, 12, 12), 31); assert.equal(anatomy.toothAt(38, 28, 24), 0, "teeth under 20 mm3 leave no trace");
  const pulpAt = (k, j, i) => anatomy.pulp.data[(grid[0].lookup[k] * size[1] + grid[1].lookup[j]) * size[2] + grid[2].lookup[i]];
  assert.equal(pulpAt(20, 12, 12), 255); assert.equal(pulpAt(2, 28, 28), 0);
  const tooth = anatomy.tooth(31), { mm, axis } = toothLength(tooth, 0.5);
  assert.ok(Math.abs(mm - 10) < 1.2, `length ${mm}`); assert.ok(Math.abs(axis[0]) > 0.95);
  // Tooth starts at z index 14, canal ends at 7: six empty 0.5 mm voxels between them.
  assert.ok(Math.abs(canalGap(tooth, anatomy, 0.5) - 3) <= 0.5); assert.equal(canalGap(tooth, anatomy, 0.5, 1), null);
  assert.equal(tooth.cut, false); assert.equal(spacing[0], 0.5);
});

test("a section's outline sits on the tooth boundary, in image pixels", async () => {
  const { anatomy, shape } = await sample(), xs = [], ys = [];
  globalThis.Path2D = class { moveTo(x, y) { xs.push(x); ys.push(y); } lineTo(x, y) { xs.push(x); ys.push(y); } closePath() {} };
  const coronal = sectionOutlines(anatomy, planeSection("coronal", 12, shape), 30, 40, 1);
  delete globalThis.Path2D;
  assert.equal(coronal.teeth.length, 1); assert.ok(coronal.canal);
  assert.equal(sectionOutlines(anatomy, planeSection("sagittal", 29, shape), 30, 40, 1).teeth.length, 0);
  xs.length = 0; ys.length = 0;
  globalThis.Path2D = class { moveTo(x, y) { xs.push(x); ys.push(y); } lineTo(x, y) { xs.push(x); ys.push(y); } closePath() {} };
  sectionOutlines({ ...anatomy, hasCanal: false, pulp: null }, planeSection("coronal", 12, shape), 30, 40, 1); delete globalThis.Path2D;
  // Voxels 8..17 cover pixels 8 to 18; rows are flipped: z 14..33 covers 6 to 26.
  for (const [value, wanted] of [[Math.min(...xs), 8], [Math.max(...xs), 18], [Math.min(...ys), 6], [Math.max(...ys), 26]]) assert.ok(Math.abs(value - wanted) < 0.3, `${value} vs ${wanted}`);
});

test("packed predictions: pulp probability and interpolated fields", () => {
  const pack = (a, b, p, q) => (a | b << 8 | p << 16 | q << 24) >>> 0;
  assert.deepEqual([...pulpProbability(Uint32Array.from([pack(1, 0, 230, 25), pack(0, 1, 200, 55), pack(0, 0, 255, 0)]))], [230, 55, 0]);
  const at = fieldSampler({ data: Uint8Array.from([0, 100]), origin: [0, 0, 4], shape: [1, 1, 2] });
  assert.equal(at(0, 0, 4.5), 50); assert.equal(at(0, 0, 9), 0);
});

test("both bundled models parse into the network the GPU engine supports", () => {
  for (const [name, classes] of [["teeth", 78], ["pulp", 2]]) {
    const steps = planNetwork(readOnnx(new Uint8Array(readFileSync(new URL(`../web/models/${name}.onnx`, import.meta.url)))));
    const count = (kind) => steps.filter((s) => s.kind === kind).length;
    assert.deepEqual([count("conv"), count("norm"), count("up"), count("head")], [22, 22, 5, 1]);
    assert.equal(steps.at(-1).parts.reduce((n, p) => n + p.w.dims[0], 0), classes);
    assert.equal(steps.filter((s) => s.inputs?.length === 2).length, 5, "five skip connections");
  }
});

test("an oblique section at rest matches the sagittal slice and turns about its centre", () => {
  const near = (a, b) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-9, `${a} vs ${b}`)), at = ({ base, du, dv }, u, v) => base.map((b, i) => b + u * du[i] + v * dv[i]);
  const rest = obliqueSection([50, 40, 30], 0, 0, 0, 20, [0.15, 0.15, 0.15]);
  near(rest.du, [0, 1, 0]); near(rest.dv, [-1, 0, 0]); near(at(rest, 10, 10), [50, 40, 30]);
  near(at(obliqueSection([50, 40, 30], 35, -20, 0, 20, [0.15, 0.15, 0.15]), 10, 10), [50, 40, 30]);
  near(at(obliqueSection([50, 40, 30], 0, 0, 0.75, 20, [0.15, 0.15, 0.15]), 10, 10), [50, 40, 35]);
  // Slices twice as thick: 10 pixels down is 1.5 mm, which is 5 slices.
  near(at(obliqueSection([50, 40, 30], 0, 0, 0, 20, [0.3, 0.15, 0.15]), 10, 20), [45, 40, 30]);
});

test("teeth cut by the scan's cylinder are flagged, and pulp of a neighbour isn't drawn", async () => {
  assert.equal((await sample({ center: [13, 13], radius: 30 })).anatomy.tooth(31).cut, false);
  const { anatomy, shape } = await sample({ center: [22, 13], radius: 13 }); assert.equal(anatomy.tooth(31).cut, true);
  globalThis.Path2D = class { moveTo() {} lineTo() {} closePath() {} };
  const count = () => sectionOutlines(anatomy, planeSection("coronal", 12, shape), 30, 40, 1).pulp.length;
  // Fill the pulp grid so its outline can't be missed, owned first by #31 and then by its neighbour.
  anatomy.pulp.data.fill(255); anatomy.pulp.owner.fill(31); assert.equal(count(), 1); anatomy.pulp.owner.fill(30); assert.equal(count(), 0);
  delete globalThis.Path2D;
});

test("without a traced arch each tooth still faces its own cheek", () => {
  const [x31, y31] = cheekSide(31), [x18] = cheekSide(18), [x8, y8] = cheekSide(8);
  assert.ok(x31 < -0.9 && Math.abs(y31) < 0.2); assert.ok(x18 > 0.9); assert.ok(y8 < -0.9 && x8 < 0);
});

test("a dental arch is derived from the teeth, right to left, or not at all", () => {
  const teeth = Array.from({ length: 16 }, (_, i) => { const t = (i - 7.5) / 7.5; return { universal: i + 1, center: [0, 40 * t * t, 100 + 60 * t] }; });
  const arch = archFromTeeth(teeth);
  assert.ok(arch[0][0] < 40 && arch.at(-1)[0] > 160, "runs past the last molars");
  assert.ok(arch.every((p, i) => !i || p[0] > arch[i - 1][0]), "never doubles back");
  assert.ok(Math.abs(arch[Math.floor(arch.length / 2)][1]) < 3, "touches the front teeth");
  assert.equal(archFromTeeth(teeth.slice(0, 7)), null);
});

test("TIFF X-rays decode exactly, LZW included, and other files are refused", async () => {
  const bytes = Uint8Array.from(Buffer.from("SUkqABYBAACAAADg4KhwRioYjgfkYmlQtmI0nA7n5Cg0MiUYj0klUwm08oVIp1UrVgs1CJBOBoVjwml43oBIqKXTBRLNiNWYrMTj0pmk/pUrGxBJhXMRCptYsdup5aMoaE81IVQGZApxbn1MLNnJRXspyqtjOEgmFAqE2IxWHdLrdrqJhOJWs12rhsPgnHNMGhGrJBKdmJxguZbNsANB6sV1A8toVXoRXINWtdWNZVtV/tR/NN+tJ+CY0JdjKBnqlsLJwrt1MR5s1+NYCt8HD06qlELxNs9XOJgvVqAhzht9C4GuwQP9BLtPthePVsr17NoJvdthR8DEKvkZBZHs1bPRusYCO1rBR+uYSA17DQOgYiC2AgAJAAABAwABAAAAFAAAAAEBAwABAAAADAAAAAIBAwABAAAACAAAAAMBAwABAAAABQAAAAYBAwABAAAAAQAAABEBBAABAAAACAAAABYBAwABAAAADAAAABcBBAABAAAADQEAABwBAwABAAAAAQAAAAAAAAA=", "base64"));
  const { width, height, gray } = await decodeTiff(bytes.buffer);
  assert.deepEqual([width, height], [20, 12]); assert.equal(gray.reduce((a, b) => a + b), 34679); assert.equal(gray[11 * 20 + 19], 45); assert.equal(gray[3 * 20 + 5], 149);
  await assert.rejects(decodeTiff(new Uint8Array(64).buffer), /not a TIFF/);
  const cmyk = bytes.slice(); for (let i = cmyk.length - 126; i < cmyk.length; i++) if (cmyk[i] === 6 && cmyk[i + 1] === 1 && cmyk[i + 2] === 3) cmyk[i + 8] = 5;
  await assert.rejects(decodeTiff(cmyk.buffer), /isn't supported/, "colour schemes it can't turn into gray are refused, not misread");
});

// A 200x160 film at the model's scale: tooth from x 40, air left of it, a bright filling, and maps that are blurry versions of the truth.
function film() {
  const width = 200, height = 160, image = new Uint8Array(width * height), maps = Object.fromEntries(["caries", "tooth", "filling", "crown", "root_filling", "implant", "lesion"].map((k) => [k, new Uint8Array(width * height)]));
  let seed = 3; const noise = () => (seed = seed * 16807 % 2147483647) / 2147483647 - 0.5, slope = (d) => Math.max(0, Math.min(1, 0.5 - d / 12)) * 230;
  for (let y = 0, p = 0; y < height; y++) for (let x = 0; x < width; x++, p++) {
    const metal = Math.max(120 - x, x - 160, 40 - y, y - 80), decay = Math.hypot(x - 48, y - 110) - 18;
    image[p] = (metal < 0 ? 235 : x >= 40 ? 130 : 15) + noise() * 10; maps.tooth[p] = slope(40 - x); maps.filling[p] = Math.max(0, slope(metal + 5) + noise() * 40); maps.caries[p] = slope(decay);
  }
  return { image, maps, width, height, factor: 1 };
}
const marks = (f, kind) => regions(f.maps[kind], f.width, f.height, 15, 25).map((m) => ({ kind, ...m }));

test("a filling is traced along its real edge, not the model's blurry one", () => {
  const f = film(), [curve, ...rest] = shapeOf(f, marks(f, "filling")[0]), xs = curve.map((p) => p[0]), ys = curve.map((p) => p[1]); assert.equal(rest.length, 0, "one clean line, no crumbs");
  for (const [value, wanted] of [[Math.min(...xs), 120], [Math.max(...xs), 160], [Math.min(...ys), 40], [Math.max(...ys), 80]]) assert.ok(Math.abs(value - wanted) < 2, `${value} vs ${wanted}`);
});

test("a cavity stops at the surface of the tooth", () => {
  const f = film(), [curve] = shapeOf(f, marks(f, "caries")[0]), left = Math.min(...curve.map((p) => p[0])); assert.ok(left > 38 && left < 43, `${left}`); assert.ok(Math.max(...curve.map((p) => p[0])) > 62);
});

test("a thin cavity is still drawn", () => {
  for (const wide of [3, 4]) { const f = film(); f.maps.caries.fill(0); f.maps.tooth.fill(255); for (let y = 100; y < 130; y++) for (let x = 60; x < 60 + wide; x++) f.maps.caries[y * 200 + x] = 230; const curves = shapeOf(f, marks(f, "caries")[0]); assert.equal(curves.length, 1, `${wide} pixels wide`); }
});

test("curves run one way round and holes the other", () => {
  const field = new Float32Array(400); for (let y = 3; y < 16; y++) for (let x = 3; x < 16; x++) field[y * 20 + x] = y > 6 && y < 11 && x > 6 && x < 11 ? 0 : 1;
  const areas = contours(field, 20, 20, 0.5).map(area).sort((a, b) => a - b); assert.equal(areas.length, 2); assert.ok(areas[0] < -10 && areas[1] > 150);
});

test("a crown inside a filling joins it, one beside it doesn't", () => {
  const w = 60, maps = { filling: new Uint8Array(3600), crown: new Uint8Array(3600) }, put = (k, x0, y0, x1, y1) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) { maps.filling[y * w + x] = 0; maps.crown[y * w + x] = 0; maps[k][y * w + x] = 200; } };
  put("filling", 5, 5, 35, 35); put("crown", 12, 12, 22, 22); put("crown", 45, 10, 55, 20);
  const found = absorb(["filling", "crown"].flatMap((kind) => regions(maps[kind], w, 60, 40, 4).map((m) => ({ kind, ...m }))), maps, w);
  assert.deepEqual(found.map((m) => [m.kind, m.pixels.length]), [["filling", 900], ["crown", 100]]); assert.equal(maps.filling[15 * w + 15], 200);
});

test("a dark area far from any root is not shown", () => {
  const mark = (kind, x, teeth = []) => ({ kind, teeth, box: [x, 100, x + 20, 120] }), found = [mark("lesion", 0), mark("lesion", 300, [14]), mark("stump", 600), mark("lesion", 640), mark("lesion", 680), mark("caries", 900)];
  assert.deepEqual(withRoots(found, 2).map((m) => `${m.kind} ${m.box[0]}`), ["lesion 300", "stump 600", "lesion 640", "caries 900"]);
});

test("a panoramic's empty margins are left out, and a film without them is read as before", () => {
  const w = 400, h = 200, image = new Uint8Array(w * h), put = (x0, y0, x1, y1) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) image[y * w + x] = 40 + (x * 7 + y * 13) % 150; };
  put(50, 20, 350, 180); for (let y = 95; y < 101; y++) image[y * w + 20] = 255; // the margin has a letter
  assert.deepEqual(content(image, w, h), [50, 20, 350, 180]);
  const plan = readingPlan(w, h, true, 1, [50, 20, 350, 180]); assert.equal(plan.factor, 3480 / 300); assert.deepEqual(plan.area, [96, 55, 304, 161]);
  assert.equal(readingPlan(w, h, true, 0.5, [50, 20, 350, 180]).factor, 3480 * 0.5 / 300); assert.deepEqual(readingPlan(w, h, false, 1, [50, 20, 350, 180]), { panoramic: false, films: 1, factor: 1400 / 300, area: [50, 20, 350, 180] });
  put(0, 0, w, h); assert.deepEqual(content(image, w, h), [0, 0, w, h]); assert.deepEqual(content(new Uint8Array(w * h), w, h), [0, 0, w, h], "an empty picture");
});

test("root-tip marks need a tooth and never sit on the film's frame", () => {
  const w = 400, h = 300, image = new Uint8Array(w * h).fill(90), tooth = new Uint8Array(w * h), map = new Uint8Array(w * h), put = (m, x0, y0, x1, y1, v) => { for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) m[y * w + x] = v; };
  put(image, 0, 0, w, 40, 255); put(tooth, 80, 50, 120, 200, 255); put(image, 80, 50, 120, 200, 200);
  put(map, 85, 200, 115, 230, 220); put(map, 300, 200, 330, 230, 220); put(map, 85, 20, 125, 48, 220); // at the root, out in the bone, on the frame by the crown
  const marks = regions(map, w, h, 15, 25); assert.equal(marks.length, 3); const kept = atRoots(marks, map, tooth, image, w, h, 1); assert.deepEqual(kept.map((m) => m.box), [[85, 200, 115, 230]]);
});

test("findings on a panoramic get the number of their tooth, or of the gap they are in", () => {
  // Two rows of 16 places, 40 wide. Missing: the lower left first molar (#19) and all upper molars.
  const best = new Uint8Array(VIEW.width * VIEW.height), left = (k) => 64 + k * 40, fdi = (k, top) => (k < 8 ? (top ? 1 : 4) : top ? 2 : 3) * 10 + (k < 8 ? 8 - k : k - 7);
  for (const top of [true, false]) for (let k = 0; k < 16; k++) { const f = fdi(k, top); if (f === 36 || (top && f % 10 > 5)) continue; for (let v = top ? 80 : 210; v < (top ? 170 : 300); v++) for (let u = left(k) + 4; u < left(k) + 36; u++) best[v * VIEW.width + u] = (Math.floor(f / 10) - 1) * 8 + f % 10; }
  best[9] = 1; // a stray speck of #8
  const seen = findTeeth(best), box = (x0, y0, x1, y1) => { const out = []; for (let v = y0; v < y1; v += 3) for (let u = x0; u < x1; u += 3) out.push([u, v]); return out; };
  assert.equal(seen.teeth.size, 25); assert.equal(seen.map[9], 0);
  assert.deepEqual(numbersAt(box(left(2) + 8, 220, left(2) + 20, 230), seen), [30]);
  assert.deepEqual(numbersAt(box(left(13) + 8, 220, left(13) + 30, 280), seen), [19], "an implant in the gap");
  assert.deepEqual(numbersAt(box(left(2) + 6, 100, left(2) + 20, 160), seen), [3], "an implant behind the last tooth");
  assert.deepEqual(numbersAt(box(left(4) + 8, 301, left(4) + 30, 312), seen, { beside: true }), [28], "a dark area below a root");
  assert.deepEqual(numbersAt(box(left(3) + 6, 150, left(5) - 6, 168), seen, { several: true }), [4, 5], "a bridge");
  assert.deepEqual([[7], [4, 5], [13, 14, 15], [13, 15], []].map(spell), ["7", "4, 5", "13–15", "13, 15", ""]);
  assert.deepEqual(numbersAt([[10, 10]], { map: seen.map, teeth: new Map() }), []);
});

test("the two looks at a panoramic become one picture of its teeth", () => {
  // Each look gives the chance of every number at a quarter of the resolution. They share their middle third.
  const side = VIEW.height / 4, looks = [0, 1].map(() => new Float32Array(33 * side * side)), put = (c, x0, x1, chance = 1) => { for (const [n, look] of looks.entries()) for (let y = 20; y < 40; y++) for (let x = x0 - n * 64; x < x1 - n * 64; x++) if (x >= 0 && x < side) look[(c * side + y) * side + x] = chance; };
  put(5, 10, 20); put(1, 90, 100); put(9, 100, 110); put(13, 170, 180); put(20, 130, 140, 0.4);
  const best = together(looks), at = (x, y) => best[(y * 4 + 2) * VIEW.width + x * 4 + 2];
  assert.deepEqual([[15, 30], [95, 30], [105, 30], [175, 30], [135, 30], [15, 60]].map((p) => at(...p)), [5, 1, 9, 13, 0, 0], "the last two: unsure, and no tooth");
  const { looks: tiles, toView, toPicture } = overview({ image: new Uint8Array(3480 * 200).fill(255), width: 3480, height: 200, factor: 1, area: [529, 0, 2951, 200] }, { mean: 0, std: 1 });
  assert.deepEqual(tiles.map((t) => t.length), [512 * 512, 512 * 512]); assert.ok(Math.abs(tiles[0][256 * 512 + 300] - 1) < 1e-6 && tiles[0][10 * 512 + 300] === 0, "black above and below the picture");
  assert.deepEqual(toPicture(...toView(600, 50)).map(Math.round), [600, 50]); assert.ok(Math.abs(toView(529, 100)[0]) < 1 && Math.abs(toView(2951, 100)[0] - VIEW.width) < 1, "the view is as wide as the teeth");
});

test("the kind of X-ray comes from its shape inside the margins", () => {
  for (const [w, h, wide] of [[2944, 1488, true], [2384, 1536, true], [800, 400, true], [1400, 1050, false], [1050, 1400, false], [692, 440, false], [1000, 800, false]]) assert.equal(isPanoramic([30, 20, 30 + w, 20 + h]), wide, `${w} x ${h}`);
  assert.deepEqual([fits(true, 1), fits(true, 0.16), fits(false, 0.4), fits(false, 2.5)], [true, false, true, false], "a bitewing read as a panoramic, and a part of a panoramic read as a small film");
});

test("the size of the teeth comes from the places where the network is sure", () => {
  assert.equal(sizeFrom([[-1, -3], [-1, -3]]), 0.5); assert.ok(Math.abs(sizeFrom([[-1, -3], [2, 1]]) - 0.5) < 0.01, "an unsure place hardly counts");
});

test("X-rays are brought to the scale and contrast the model learned", () => {
  assert.equal(readingPlan(846, 662).factor, 1400 / 846); 
  const wide = readingPlan(2944, 1488, true); assert.ok(wide.factor === 3480 / 2944 && wide.area[0] > 300 && wide.area[3] < 1350);
  // A close-up shows larger teeth, so it is enlarged less. A guess close to a whole film counts as one.
  assert.equal(readingPlan(512, 400, false, 0.5).factor, 700 / 512); assert.equal(readingPlan(846, 662, false, 1.1).factor, 1400 / 846); assert.equal(readingPlan(500, 500, false, 0.01).factor, 280 / 500);
  // Part of a panoramic has no band to look for.
  assert.deepEqual(readingPlan(1000, 800, true, 0.4), { panoramic: true, films: 0.4, factor: 3480 * 0.4 / 1000, area: [0, 0, 1000, 800] });
  const checks = Uint8Array.from({ length: 64 }, (_, p) => ((p % 8) + (p >> 3)) % 2 ? 200 : 0), small = preshrink(checks, 8, 8, 0.25);
  assert.deepEqual([small.width, small.height, small.scale], [2, 2, 4]); assert.ok(small.image.every((v) => v === 100), "fine noise averages out"); assert.equal(preshrink(checks, 8, 8, 0.8).image, checks);
  const image = Float32Array.from({ length: 1000 }, (_, i) => i < 200 ? 0 : 1000 + i); // black surround, then a ramp
  const out = normalise(image); assert.equal(out[100], 0); assert.ok(out[210] < 5 && out[995] > 250 && Math.abs(out[600] - 127) < 3);
});

test("marks are separate connected areas, strongest first", () => {
  const map = new Uint8Array(200), paint = (x, y, v) => { map[y * 20 + x] = v; };
  for (let x = 2; x < 6; x++) for (let y = 2; y < 6; y++) paint(x, y, 90);
  for (let x = 12; x < 16; x++) for (let y = 3; y < 7; y++) paint(x, y, 60); paint(13, 5, 204); paint(9, 9, 255);
  const found = regions(map, 20, 10, 40, 4);
  assert.deepEqual(found.map((f) => [f.peak, f.box]), [[0.8, [12, 3, 16, 7]], [90 / 255, [2, 2, 6, 6]]], "single pixels are ignored");
  // Two cavities on touching teeth: joined in the map, kept apart by the dip between them.
  const pair = Uint8Array.from({ length: 100 }, (_, p) => { const x = p % 20; return x < 5 ? 200 : x < 8 ? 60 : x < 13 ? 120 : 0; });
  assert.deepEqual(regions(pair, 20, 5, 40, 4).map((f) => f.peak), [200 / 255, 120 / 255]);
  assert.equal(regions(pair.map((v) => v === 60 ? 110 : v), 20, 5, 40, 4).length, 1, "a shallow dip is one mark");
  assert.deepEqual([...onTeeth(Uint8Array.from([200, 200, 200]), Uint8Array.from([100, 204, 166]))], [0, 200, 101]);
  const row = (...v) => Uint8Array.from(v), kinds = settle({ caries: row(200, 200), tooth: row(0, 255), filling: row(90, 0), crown: row(180, 40), implant: row(10, 60), root_filling: row(70, 0), lesion: row(5, 0) });
  assert.deepEqual([kinds.caries, kinds.filling, kinds.crown, kinds.implant, kinds.root_filling].map((m) => [...m]), [[0, 200], [0, 0], [180, 0], [0, 60], [70, 0]], "one kind per restoration, root fillings may sit under it");
});

// Reads scans and X-rays from the files dental software exports. Files are recognised by content, not
// by name. Volumes come out as Int16 (z up, y to the back, x to the patient's left), whatever way
// the file stored them. Decoders for compressed DICOM load only when a file needs one.
import * as parserModule from "./vendor/dicomParser.min.js?v=20270101a";
import * as zipModule from "./vendor/jszip.min.js?v=20270101a";

// Both are classic scripts: browsers get a global, Node a module.
const dicomParser = globalThis.dicomParser || parserModule.default, JSZip = globalThis.JSZip || zipModule.default;
const LIMIT = 268435456; // voxels; larger scans are halved while reading
const text = (bytes, from, to) => String.fromCharCode(...bytes.subarray(from, to));
const numbers = (value) => { const list = value ? value.split("\\").map(Number) : []; return list.length && list.every(Number.isFinite) ? list : null; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const median = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
async function inflate(bytes, format) {
  const reader = new Blob([bytes]).stream().pipeThrough(new DecompressionStream(format)).getReader(), parts = []; let size = 0;
  // DICOM pads files to an even length; the stray byte after the data is an error to the browser.
  try { for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); size += value.length; } } catch (error) { if (!size) throw new Error("its compressed data is damaged"); }
  const out = new Uint8Array(size); let at = 0; for (const part of parts) { out.set(part, at); at += part.length; } return out;
}

// ---------- what a file is ----------
export function kindOf(bytes, name = "") {
  if (bytes.length > 132 && text(bytes, 128, 132) === "DICM") return "dicom";
  if (bytes[0] === 0x50 && bytes[1] === 0x4b && bytes[2] === 3) return "zip";
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) return "gzip";
  if (text(bytes, 0, 4) === "NRRD") return "nrrd";
  if (/^(ObjectType|NDims|Comment)\s*=/.test(text(bytes, 0, 40))) return "metaimage";
  if (bytes.length > 348) { const view = new DataView(bytes.buffer, bytes.byteOffset); for (const little of [true, false]) if ([348, 540].includes(view.getInt32(0, little))) return "nifti"; }
  // DICOM without its preamble starts straight at a group 0002 or 0008 element.
  if (bytes.length > 132 && ((bytes[0] === 8 || bytes[0] === 2) && bytes[1] === 0 && bytes[3] === 0) && !/\.(xml|txt|json|ini|exe|dll)$/i.test(name)) return "bare-dicom";
  return null;
}
export const isDicom = (bytes) => ["dicom", "bare-dicom"].includes(kindOf(bytes));

// ---------- DICOM ----------
const SYNTAX = {
  "1.2.840.10008.1.2.5": "rle", "1.2.840.10008.1.2.4.50": "jpeg8", "1.2.840.10008.1.2.4.51": "jpeg12",
  "1.2.840.10008.1.2.4.57": "lossless", "1.2.840.10008.1.2.4.70": "lossless", "1.2.840.10008.1.2.4.80": "jpegls", "1.2.840.10008.1.2.4.81": "jpegls",
  "1.2.840.10008.1.2.4.90": "jpeg2000", "1.2.840.10008.1.2.4.91": "jpeg2000", "1.2.840.10008.1.2.4.201": "htj2k", "1.2.840.10008.1.2.4.202": "htj2k", "1.2.840.10008.1.2.4.203": "htj2k",
};
const PLAIN = new Set(["1.2.840.10008.1.2", "1.2.840.10008.1.2.1", "1.2.840.10008.1.2.2", "1.2.840.10008.1.2.1.99"]);
const loaded = new Map();
const once = (name, load) => { if (!loaded.has(name)) loaded.set(name, load()); return loaded.get(name); };
async function wasmFile(name) {
  const url = new URL(`./vendor/codecs/${name}`, import.meta.url);
  if (url.protocol === "file:") return (await import("node:fs/promises")).readFile(url);
  const response = await fetch(url); if (!response.ok) throw new Error("a decoder didn't download"); return response.arrayBuffer();
}
const codec = {
  lossless: () => once("lossless", async () => { const { Decoder } = await import("./vendor/lossless-min.js?v=20270101a"), decoder = new Decoder(); return (bytes) => { const out = decoder.decode(bytes.buffer, bytes.byteOffset, bytes.length); return new Uint8Array(out.buffer, out.byteOffset || 0, out.byteLength); }; }),
  jpegls: () => once("jpegls", async () => wasmDecoder((await import("./vendor/codecs/charls.js?v=20270101a")).default, "charls.wasm", "JpegLSDecoder")),
  jpeg2000: () => once("jpeg2000", async () => wasmDecoder((await import("./vendor/codecs/openjpeg.js?v=20270101a")).default, "openjpeg.wasm", "J2KDecoder")),
  jpeg12: () => once("jpeg12", async () => wasmDecoder((await import("./vendor/codecs/jpeg12.js?v=20270101a")).default, "jpeg12.wasm", "JPEGDecoder")),
};
async function wasmDecoder(create, file, kind) {
  const module = await create({ wasmBinary: await wasmFile(file) });
  return (bytes) => {
    const decoder = new module[kind]();
    try { decoder.getEncodedBuffer(bytes.length).set(bytes); decoder.decode(); return Uint8Array.from(decoder.getDecodedBuffer()); } finally { decoder.delete(); }
  };
}
async function decodeJpeg8(bytes) {
  if (typeof createImageBitmap === "undefined") throw new Error("this browser can't decode JPEG here");
  const image = await createImageBitmap(new Blob([bytes], { type: "image/jpeg" }), { colorSpaceConversion: "none" }), canvas = new OffscreenCanvas(image.width, image.height), context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0); return context.getImageData(0, 0, image.width, image.height).data;
}
function decodeRle(bytes, pixels, stride) {
  const view = new DataView(bytes.buffer, bytes.byteOffset), count = view.getUint32(0, true), out = new Uint8Array(pixels * stride);
  for (let s = 0; s < count && s < stride; s++) {
    let i = view.getUint32(4 + s * 4, true), n = 0; const end = s + 1 < count ? view.getUint32(8 + s * 4, true) : bytes.length;
    // Segments run from the most significant byte down, sample by sample.
    const put = (v) => { if (n < pixels) out[n++ * stride + (stride - 1 - s)] = v; };
    while (i < end && n < pixels) { const c = bytes[i++]; if (c < 128) for (let k = 0; k <= c; k++) put(bytes[i++]); else if (c > 128) { const v = bytes[i++]; for (let k = 0; k < 257 - c; k++) put(v); } }
  }
  return out;
}

async function parseDicom(bytes) {
  try { return await parseSet(bytes); } catch { throw new Error("the file is damaged or cut short"); } // the parser throws strings and objects
}
async function parseSet(bytes) {
  const bare = kindOf(bytes) === "bare-dicom";
  if (!bare) {
    // The deflated syntax compresses everything after the file meta group.
    const meta = dicomParser.readPart10Header(bytes);
    if (meta.string("x00020010") === "1.2.840.10008.1.2.1.99") {
      const rest = await inflate(bytes.subarray(meta.position), "deflate-raw"), whole = new Uint8Array(meta.position + rest.length);
      whole.set(bytes.subarray(0, meta.position)); whole.set(rest, meta.position);
      const stream = new dicomParser.ByteStream(dicomParser.littleEndianByteArrayParser, whole, meta.position), elements = { ...meta.elements }, set = new dicomParser.DataSet(stream.byteArrayParser, whole, elements);
      dicomParser.parseDicomDataSetExplicit(set, stream, whole.length); return set;
    }
    return dicomParser.parseDicom(bytes);
  }
  const explicit = /^[A-Z]{2}$/.test(text(bytes, 4, 6));
  return dicomParser.parseDicom(bytes, { TransferSyntaxUID: explicit ? "1.2.840.10008.1.2.1" : "1.2.840.10008.1.2" });
}
const item = (dataset, tag, index = 0) => dataset?.elements[tag]?.items?.[index]?.dataSet;
const real = (dataset, tag) => numbers(dataset?.string(tag))?.[0];

// Header fields shared by every frame.
function describe(set) {
  const syntax = set.string("x00020010") || "1.2.840.10008.1.2";
  return {
    syntax, big: syntax === "1.2.840.10008.1.2.2", rows: set.uint16("x00280010"), columns: set.uint16("x00280011"), frames: Math.max(1, set.intString("x00280008") || 1), samples: set.uint16("x00280002") || 1,
    allocated: set.uint16("x00280100") || 16, stored: set.uint16("x00280101") || set.uint16("x00280100") || 16, high: set.uint16("x00280102"), signed: set.uint16("x00280103") === 1, planar: set.uint16("x00280006") === 1,
    inverted: set.string("x00280004") === "MONOCHROME1", series: set.string("x0020000e") || "", modality: set.string("x00080060") || "", maker: set.string("x00080070") || "", model: set.string("x00081090") || "",
    description: set.string("x0008103e") || "", window: [real(set, "x00281050"), real(set, "x00281051")],
  };
}
// Position, orientation, spacing and rescale of one frame, from wherever this kind of file keeps them.
function placeOf(set, info, frame) {
  const shared = item(set, "x52009229"), own = item(set, "x52009230", frame), pick = (group, tag) => numbers((item(own, group) || item(shared, group))?.string(tag));
  const measure = item(own, "x00289110") || item(shared, "x00289110"), change = item(own, "x00289145") || item(shared, "x00289145");
  const origin = pick("x00209113", "x00200032") || numbers(set.string("x00200032")), axes = pick("x00209116", "x00200037") || numbers(set.string("x00200037"));
  const spacing = numbers(measure?.string("x00280030")) || numbers(set.string("x00280030")) || numbers(set.string("x00181164"));
  const thickness = real(measure, "x00180088") ?? real(set, "x00180088") ?? real(measure, "x00180050") ?? real(set, "x00180050"), offsets = info.frames > 1 && !own ? numbers(set.string("x3004000c")) : null;
  return {
    axes: axes?.length === 6 ? axes : null, origin: origin?.length === 3 && !(info.frames > 1 && !own && !offsets) ? origin : null, offset: offsets?.[frame], spacing: spacing?.length >= 2 && spacing[0] > 0 && spacing[1] > 0 ? spacing.slice(0, 2) : null, thickness: Math.abs(thickness) > 0 ? Math.abs(thickness) : null,
    slope: real(change, "x00281053") ?? real(set, "x00281053") ?? 1, intercept: real(change, "x00281052") ?? real(set, "x00281052") ?? 0,
    number: info.frames > 1 ? frame : real(set, "x00200013"), location: info.frames > 1 ? undefined : real(set, "x00201041"),
  };
}

// One frame as numbers, before rescaling. Colour becomes gray.
async function framePixels(set, info, frame) {
  const bytes = set.byteArray, element = set.elements.x7fe00010, pixels = info.rows * info.columns, wide = info.allocated > 8, each = wide ? 2 : 1, kind = SYNTAX[info.syntax];
  if (!element) throw new Error("a file has no image in it");
  if (![8, 16].includes(info.allocated)) throw new Error(`${info.allocated}-bit images aren't supported`);
  let raw, little = true, samples = info.samples, planar = info.planar;
  if (element.encapsulatedPixelData || element.fragments) {
    const { fragments = [], basicOffsetTable = [] } = element; let coded;
    if (info.frames === 1) coded = dicomParser.readEncapsulatedPixelDataFromFragments(set, element, 0, fragments.length);
    else if (basicOffsetTable.length === info.frames) coded = dicomParser.readEncapsulatedImageFrame(set, element, frame);
    else if (fragments.length === info.frames) coded = dicomParser.readEncapsulatedPixelDataFromFragments(set, element, frame, 1);
    else coded = dicomParser.readEncapsulatedImageFrame(set, element, frame, info.table ||= dicomParser.createJPEGBasicOffsetTable(set, element));
    coded = Uint8Array.from(coded);
    if (kind === "rle") { raw = decodeRle(coded, pixels, each * samples); if (samples > 1) planar = false; }
    else if (kind === "jpeg8" && !wide) { const rgba = await decodeJpeg8(coded), out = new Float32Array(pixels); for (let p = 0; p < pixels; p++) out[p] = (rgba[p * 4] + rgba[p * 4 + 1] + rgba[p * 4 + 2]) / 3; return out; }
    else if (codec[kind === "jpeg8" ? "jpeg12" : kind]) { raw = (await codec[kind === "jpeg8" ? "jpeg12" : kind]())(coded); planar = false; }
    else throw new Error(`its compression (${kind === "htj2k" ? "HTJ2K" : info.syntax}) isn't supported; export it uncompressed`);
  } else {
    if (!PLAIN.has(info.syntax) && kind) throw new Error("a file is damaged");
    const size = pixels * samples * each, from = element.dataOffset + frame * size; if (from + size > bytes.length) throw new Error("a file is cut short");
    raw = bytes.subarray(from, from + size); little = !info.big;
  }
  if (raw.length < pixels * samples * each) throw new Error("an image is smaller than its header says");
  const view = new DataView(raw.buffer, raw.byteOffset, raw.byteLength), out = new Float32Array(pixels), shift = Math.max(0, (info.high ?? info.stored - 1) + 1 - info.stored), mask = 2 ** info.stored - 1, sign = 2 ** (info.stored - 1);
  const value = (index) => { let v = wide ? view.getUint16(index * 2, little) : raw[index]; v = (v >> (kind && kind !== "rle" ? 0 : shift)) & mask; return info.signed && v >= sign ? v - mask - 1 : v; };
  if (samples === 1) for (let p = 0; p < pixels; p++) out[p] = value(p);
  else for (let p = 0; p < pixels; p++) out[p] = planar ? (value(p) + value(p + pixels) + value(p + 2 * pixels)) / 3 : (value(p * samples) + value(p * samples + 1) + value(p * samples + 2)) / 3;
  return out;
}

// A single X-ray: {width, height, gray, panoramic, spacing}. For the X-ray page.
export async function readXray(bytes) {
  const set = await parseDicom(bytes), info = describe(set);
  if (!info.rows || !info.columns) throw new Error("it has no image in it");
  if (info.frames > 10) throw new Error("it's a 3D scan; open it on the CT page");
  const gray = await framePixels(set, info, 0);
  if (info.inverted) { const top = gray.reduce((a, b) => Math.max(a, b), 0); for (let p = 0; p < gray.length; p++) gray[p] = top - gray[p]; }
  const lowest = gray.reduce((a, b) => Math.min(a, b), Infinity); if (lowest < 0) for (let p = 0; p < gray.length; p++) gray[p] -= lowest;
  return { width: info.columns, height: info.rows, gray, panoramic: info.modality === "PX" ? true : info.modality === "IO" ? false : undefined };
}

// ---------- volumes ----------
// Turns a volume to z up, y back, x left. directions: LPS unit vectors of the slowest to fastest axis.
export function reorient(volume, shape, spacing, directions) {
  const taken = new Set(), source = [], flip = [];
  // Output axis z, y, x runs along body axis 2, 1, 0; find the stored axis that follows each best.
  const pairs = []; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) pairs.push([Math.abs(directions[b][2 - a]), a, b]);
  for (const [, a, b] of pairs.sort((p, q) => q[0] - p[0])) if (source[a] === undefined && !taken.has(b)) { source[a] = b; flip[a] = directions[b][2 - a] < 0; taken.add(b); }
  if (source.every((b, a) => b === a) && !flip.some(Boolean)) return { volume, shape, spacing };
  const strides = [shape[1] * shape[2], shape[2], 1], out = new volume.constructor(volume.length), next = source.map((b) => shape[b]);
  const start = source.reduce((sum, b, a) => sum + (flip[a] ? (shape[b] - 1) * strides[b] : 0), 0), [sz, sy, sx] = source.map((b, a) => flip[a] ? -strides[b] : strides[b]);
  for (let k = 0, p = 0; k < next[0]; k++) for (let j = 0; j < next[1]; j++) { let q = start + k * sz + j * sy; for (let i = 0; i < next[2]; i++, p++, q += sx) out[p] = volume[q]; }
  return { volume: out, shape: next, spacing: spacing && source.map((b) => spacing[b]) };
}

// Scanners disagree on what gray means. Finds air and soft tissue in the histogram and, when they
// aren't near -1000 and 0, shifts and scales so they are. True densities stay unknown either way.
export function levelGrays(volume, trusted = false) {
  const step = Math.max(1, Math.floor(volume.length / 2e6)), sample = []; for (let p = 0; p < volume.length; p += step) sample.push(volume[p]);
  const sorted = Float32Array.from(sample).sort(), at = (q) => sorted[Math.floor(q * (sorted.length - 1))], low = at(0.001), high = at(0.995), bins = 200, width = (high - low) / bins;
  if (!(width > 0)) return null;
  // Already on the usual scale: a good share of air at -1000, and of tissue around 0.
  let air0 = 0, tissue0 = 0; for (const v of sorted) if (Math.abs(v + 1000) < 60) air0++; else if (v > -200 && v < 400) tissue0++;
  if (air0 > sorted.length * 0.05 && tissue0 > sorted.length * 0.05) return null;
  const counts = new Float32Array(bins); let floor = 0; for (const v of sorted) if (v <= low) floor++; else if (v < high) counts[Math.min(bins - 1, Math.floor((v - low) / width))]++;
  const soft = counts.map((_, i) => { let s = 0, n = 0; for (let d = -4; d <= 4; d++) if (counts[i + d] !== undefined) { s += counts[i + d]; n++; } return s / n; });
  const peaks = []; for (let i = 0; i < bins; i++) if (soft[i] > sorted.length * 0.0015 && soft.slice(Math.max(0, i - 8), i + 9).every((v) => v <= soft[i])) if (!peaks.length || i - peaks.at(-1) > 8) peaks.push(i);
  const level = (i) => low + (i + 0.5) * width, clipped = floor > sorted.length * 0.02;
  const tissue = (clipped ? peaks.filter((i) => i > 8) : peaks.slice(1)).reduce((a, b) => a === null || soft[b] > soft[a] ? b : a, null);
  if (tissue === null) return null;
  // Many scanners clip air to one value. A strong peak between it and tissue means that value is only padding.
  const mass = (i) => { let sum = 0; for (let b = Math.max(0, i - 6); b <= Math.min(bins - 1, i + 6); b++) sum += counts[b]; return sum; };
  const between = peaks.find((i) => i < tissue - 15 && mass(i) > sorted.length * 0.05), air = clipped && between === undefined ? low : level(between ?? peaks[0]), gap = level(tissue) - air;
  if (gap < width * 15 || (trusted && air > -300 && air < 400)) return null; // a crop without air: that peak is tissue
  if (Math.abs(air + 1000) < 250 && level(tissue) > -300 && level(tissue) < 450) return null;
  const scale = 1000 / gap, offset = -1000 - air * scale;
  for (let p = 0; p < volume.length; p++) { const v = volume[p] * scale + offset; volume[p] = v < -1000 ? -1000 : v > 32767 ? 32767 : v; }
  return { air, tissue: level(tissue) };
}
const clip = (v) => v < -32768 ? -32768 : v > 32767 ? 32767 : Math.round(v);

// Decoded images that aren't slices of a volume, however many there are.
const singleImage = (many) => Object.assign(new Error(many ? "those are X-rays, not a 3D scan" : "that's a single X-ray, not a 3D scan"), { xray: true, many });
const FLAT = new Set(["IO", "PX", "DX", "CR", "MG", "XC", "ES", "DOC", "SR"]);
const distinct = (slices, get) => { const values = slices.map(get); return values.every(Number.isFinite) && new Set(values.map((v) => v.toFixed(3))).size >= slices.length * 0.8; };

async function readDicomVolume(entries, progress) {
  // First only the headers, to find the scan among scouts, screenshots, films and other series.
  const series = new Map(); let skipped = 0, done = 0, failure = null, flat = 0, open = { entry: null, set: null };
  const load = async (entry) => { if (open.entry !== entry) { open = { entry: null, set: null }; const bytes = await entry.bytes(); open = { entry, set: isDicom(bytes) ? await parseDicom(bytes) : null }; } return open.set; };
  for (const entry of entries) {
    try {
      const set = await load(entry), info = set && describe(set);
      if (info?.rows && set.elements.x7fe00010) {
        if (FLAT.has(info.modality)) flat++;
        else {
          const key = [info.series, info.rows, info.columns, (placeOf(set, info, 0).axes || []).map((v) => v.toFixed(2)).join()].join("|"); if (!series.has(key)) series.set(key, { info, slices: [] });
          for (let f = 0; f < info.frames; f++) series.get(key).slices.push({ ...placeOf(set, info, f), entry, frame: f, name: entry.name });
        }
      }
    } catch (error) { failure = error; skipped++; }
    if (++done % 16 === 0) progress(done / entries.length * 0.2);
  }
  const groups = [...series.values()];
  for (const group of groups) {
    const { slices, info } = group, axes = slices.find((s) => s.axes)?.axes || [1, 0, 0, 0, 1, 0]; group.axes = axes; group.normal = cross(axes.slice(0, 3), axes.slice(3));
    slices.forEach((s) => { s.at = s.origin ? dot(s.origin, group.normal) + (s.offset || 0) : NaN; });
    // Order by position along the stack. Some exports leave positions out or repeat one; file numbers come last.
    const fileNumber = (s) => { const found = s.name.match(/\d+/g); return found ? +found.at(-1) : NaN; };
    group.order = distinct(slices, (s) => s.at) ? "at" : distinct(slices, (s) => s.location ?? NaN) ? "location" : distinct(slices, (s) => s.number ?? NaN) ? "number" : null;
    if (!group.order) slices.forEach((s, i) => { s.number = Number.isFinite(fileNumber(s)) ? fileNumber(s) : i; });
    slices.sort((a, b) => a[group.order || "number"] - b[group.order || "number"]);
    if (group.order === "at" || group.order === "location") group.slices = slices.filter((s, i) => !i || s[group.order] - slices[i - 1][group.order] > 1e-3);
    // Screenshots and reports come without any geometry.
    group.solid = group.slices.length >= 10 && (info.modality === "CT" || info.modality === "" || !!slices[0].spacing || !!slices[0].axes);
    group.rank = [group.order === "at" && slices[0].axes ? 1 : 0, group.slices.length * info.rows * info.columns];
  }
  const solid = groups.filter((g) => g.solid).sort((a, b) => b.rank[0] - a.rank[0] || b.rank[1] - a.rank[1]), best = solid[0];
  if (!best) {
    if (flat || groups.some((g) => g.slices.length === 1)) throw singleImage(flat > 1);
    throw failure || new Error(groups.length ? "there are too few slices for a 3D scan" : "no scan was found in there");
  }
  const { info, slices, order, axes, normal } = best, row = axes.slice(0, 3), column = axes.slice(3), notes = [];
  const half = info.rows * info.columns * slices.length > LIMIT, thin = half ? 2 : 1, rows = Math.floor(info.rows / thin), columns = Math.floor(info.columns / thin), depthCount = Math.floor(slices.length / thin), plane = rows * columns;
  const gaps = order === "at" || order === "location" ? slices.slice(1).map((s, i) => s[order] - slices[i][order]) : [], depth = gaps.length ? median(gaps) : slices[0].thickness, inPlane = slices[0].spacing;
  const volume = new Int16Array(depthCount * plane), missing = new Set();
  // Reads every slice into the volume as value * scale + offset; returns the range before that.
  const fill = async (scale = 1, offset = 0, from = 0.2, to = 1) => {
    let low = Infinity, high = -Infinity, over = 0;
    for (let n = 0; n < depthCount * thin; n++) {
      const slice = slices[n], at = Math.floor(n / thin) * plane;
      try {
        const set = await load(slice.entry), pixels = await framePixels(set, describe(set), slice.frame), turn = info.inverted ? -1 : 1, slope = slice.slope * scale * turn, intercept = slice.intercept * scale * turn + offset;
        for (let p = 0; p < pixels.length; p++) { const v = pixels[p] = pixels[p] * slope + intercept; if (v < low) low = v; if (v > high) high = v; if (v > 32767 || v < -32768) over++; }
        if (!half) for (let p = 0; p < plane; p++) volume[at + p] = clip(pixels[p]);
        else for (let j = 0, p = at; j < rows; j++) for (let i = 0; i < columns; i++, p++) { const q = 2 * j * info.columns + 2 * i; volume[p] += clip((pixels[q] + pixels[q + 1] + pixels[q + info.columns] + pixels[q + info.columns + 1]) / 8); }
      } catch (error) { failure = error; missing.add(n); if (missing.size > slices.length * 0.1) throw error; }
      if (n % 8 === 0) progress(from + (to - from) * n / slices.length);
    }
    return { low, high, over: over / (slices.length * info.rows * info.columns) };
  };
  const range = await fill(), fit = stretch(range); if (fit) { volume.fill(0); await fill(fit.scale, fit.offset); }
  for (const n of [...missing].sort((a, b) => a - b)) { // a damaged slice becomes a copy of its neighbour
    const k = Math.floor(n / thin), from = k ? k - 1 : 1; if (k >= depthCount) continue;
    if (half && !missing.has(n ^ 1)) for (let p = k * plane; p < (k + 1) * plane; p++) volume[p] *= 2; else volume.copyWithin(k * plane, from * plane, (from + 1) * plane);
  }
  if (gaps.some((g) => Math.abs(g - depth) > depth * 0.2)) notes.push("Some slices are missing or unevenly spaced, so parts may look stretched.");
  if (solid.length > 1) notes.push(`Opened the largest of ${solid.length} scans.`);
  if (skipped + missing.size) notes.push(`${skipped + missing.size} file${skipped + missing.size === 1 ? "" : "s"} couldn't be read.`);
  if (half) notes.push("Large scan, shown at half resolution.");
  if (!slices[0].axes || (order !== "at" && order !== "location")) notes.push("This file doesn't say which way is up or left, so check before trusting sides.");
  const spacing = inPlane && depth ? [depth * thin, inPlane[0] * thin, inPlane[1] * thin] : null, turned = reorient(volume, [depthCount, rows, columns], spacing, [normal, column, row]);
  return { ...turned, notes, window: fit ? null : info.window, model: info.model || info.maker || info.modality || "CBCT", scale: 1 / thin, kept: turned.volume === volume, trusted: !fit && (slices[0].intercept <= -100 || (info.signed && range.low < -200)) };
}

// How to fit values into 16 bits when they overflow, or are fractions; null when they fit as they are.
function stretch({ low, high, over }) {
  if (!(high > low) || (over < 0.001 && high - low >= 100)) return null;
  const scale = 30000 / (high - low); return { scale, offset: -low * scale };
}
// ---------- research formats ----------
const READERS = { int8: ["getInt8", 1], uint8: ["getUint8", 1], int16: ["getInt16", 2], uint16: ["getUint16", 2], int32: ["getInt32", 4], uint32: ["getUint32", 4], float32: ["getFloat32", 4], float64: ["getFloat64", 8] };
function toInt16(bytes, offset, count, type, little, slope = 1, intercept = 0) {
  if (!READERS[type]) throw new Error(`its number format (${type}) isn't supported`);
  const [method, size] = READERS[type], view = new DataView(bytes.buffer, bytes.byteOffset); if (offset + count * size > bytes.length) throw new Error("the file is cut short");
  const out = new Int16Array(count), read = (i) => { const v = view[method](offset + i * size, little) * slope + intercept; return Number.isFinite(v) ? v : 0; };
  let low = Infinity, high = -Infinity, over = 0; for (let i = 0; i < count; i++) { const v = read(i); if (v < low) low = v; if (v > high) high = v; if (v > 32767 || v < -32768) over++; }
  const fit = stretch({ low, high, over: over / count }) || { scale: 1, offset: 0 }; for (let i = 0; i < count; i++) out[i] = clip(read(i) * fit.scale + fit.offset);
  return out;
}
const unit = (v) => { const l = Math.hypot(...v) || 1; return v.map((n) => n / l); };
function grid(volume, sizes, vectors) { // sizes and LPS vectors, fastest axis first
  return reorient(volume, [sizes[2], sizes[1], sizes[0]], [2, 1, 0].map((a) => Math.hypot(...vectors[a])), [2, 1, 0].map((a) => unit(vectors[a])));
}
export function readNifti(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset), little = [348, 540].includes(view.getInt32(0, true)), two = view.getInt32(0, little) === 540;
  const int = (o) => two ? Number(view.getBigInt64(o, little)) : view.getInt16(o, little), float = (o) => two ? view.getFloat64(o, little) : view.getFloat32(o, little), wide = two ? 8 : 4;
  const dims = Array.from({ length: 8 }, (_, i) => int((two ? 16 : 40) + i * (two ? 8 : 2))), type = { 2: "uint8", 4: "int16", 8: "int32", 16: "float32", 64: "float64", 256: "int8", 512: "uint16", 768: "uint32" }[view.getInt16(two ? 12 : 70, little)];
  const pixel = Array.from({ length: 4 }, (_, i) => float((two ? 104 : 76) + i * wide)), offset = two ? Number(view.getBigInt64(168, little)) : view.getFloat32(108, little), slope = float(two ? 176 : 112), intercept = float(two ? 184 : 116);
  if (dims[0] < 3 || dims[3] < 10) throw new Error("it isn't a 3D scan");
  const q = two ? view.getInt32(344, little) : view.getInt16(252, little), s = two ? view.getInt32(348, little) : view.getInt16(254, little); let m;
  if (s > 0) m = [0, 1, 2].map((r) => [0, 1, 2].map((c) => float((two ? 400 : 280) + (r * 4 + c) * wide)));
  else if (q > 0) {
    const [b, c, d] = [0, 1, 2].map((i) => float((two ? 352 : 256) + i * wide)), a = Math.sqrt(Math.max(0, 1 - b * b - c * c - d * d)), f = pixel[0] < 0 ? -1 : 1;
    m = [[a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)], [2 * (b * c + a * d), a * a + c * c - b * b - d * d, 2 * (c * d - a * b)], [2 * (b * d - a * c), 2 * (c * d + a * b), a * a + d * d - b * b - c * c]].map((r) => r.map((v, i) => v * pixel[i + 1] * (i === 2 ? f : 1)));
  } else m = [[pixel[1], 0, 0], [0, pixel[2], 0], [0, 0, pixel[3]]];
  // NIfTI counts right-to-left and back-to-front; DICOM and this viewer the other way.
  const vectors = [0, 1, 2].map((c) => [-m[0][c], -m[1][c], m[2][c]]), count = dims[1] * dims[2] * dims[3];
  if (count > 2 * LIMIT) throw new Error("the scan is too large");
  return { ...grid(toInt16(bytes, offset, count, type, little, Number.isFinite(slope) && slope ? slope : 1, slope && Number.isFinite(intercept) ? intercept : 0), dims.slice(1, 4), vectors), notes: [], model: "NIfTI" };
}
export async function readNrrd(bytes) {
  let end = 0; while (end < bytes.length && !(bytes[end] === 10 && (bytes[end + 1] === 10 || (bytes[end + 1] === 13 && bytes[end + 2] === 10)))) end++;
  const field = Object.fromEntries(text(bytes, 0, Math.min(end, 60000)).split(/\r?\n/).map((l) => l.match(/^([^:#]+):=?\s*(.*)$/)).filter(Boolean).map((m) => [m[1].trim().toLowerCase(), m[2].trim()]));
  if (field["data file"] || field.datafile) throw new Error("its image data is in a separate file; save it as a single .nrrd");
  const sizes = field.sizes?.split(/\s+/).map(Number); if (sizes?.length !== 3) throw new Error("it isn't a 3D scan");
  const type = { short: "int16", int16_t: "int16", "signed short": "int16", "unsigned short": "uint16", ushort: "uint16", uint16_t: "uint16", "unsigned char": "uint8", uchar: "uint8", uint8_t: "uint8", int: "int32", int32_t: "int32", float: "float32", double: "float64" }[field.type] || field.type;
  let data = bytes.subarray(end + (bytes[end + 1] === 13 ? 3 : 2)); if (/^gz/.test(field.encoding)) data = await inflate(data, "gzip"); else if (field.encoding !== "raw") throw new Error("its encoding isn't supported");
  const listed = (field["space directions"] || "").match(/\(([^)]+)\)/g)?.map((v) => v.slice(1, -1).split(",").map(Number)), step = field.spacings?.split(/\s+/).map(Number) || [1, 1, 1], space = (field.space || "left-posterior-superior").toLowerCase();
  const sign = /^(ras|right-anterior)/.test(space) ? [-1, -1, 1] : /^(las|left-anterior)/.test(space) ? [1, -1, 1] : [1, 1, 1], vectors = listed?.length === 3 ? listed.map((v) => v.map((n, i) => n * sign[i])) : [[step[0], 0, 0], [0, step[1], 0], [0, 0, step[2]]];
  return { ...grid(toInt16(data, 0, sizes[0] * sizes[1] * sizes[2], type, field.endian !== "big"), sizes, vectors), notes: [], model: "NRRD" };
}
export async function readMetaImage(bytes, others = []) {
  const header = text(bytes, 0, Math.min(bytes.length, 8000)), found = header.match(/ElementDataFile\s*=\s*(\S+)[^\n]*\n?/); if (!found) throw new Error("it isn't a 3D scan");
  const field = Object.fromEntries(header.slice(0, found.index).split(/\r?\n/).map((l) => l.split(/\s*=\s*/)).filter((p) => p.length === 2)), list = (name) => field[name]?.trim().split(/\s+/).map(Number);
  let data = bytes.subarray(found.index + found[0].length);
  if (found[1] !== "LOCAL") { const raw = others.find((e) => e.name.split("/").at(-1) === found[1]); if (!raw) throw new Error(`it also needs ${found[1]}; open both together`); data = await raw.bytes(); }
  if (/true/i.test(field.CompressedData)) data = await inflate(data, "deflate");
  const sizes = list("DimSize"), step = list("ElementSpacing") || [1, 1, 1], m = list("TransformMatrix") || list("Orientation") || [1, 0, 0, 0, 1, 0, 0, 0, 1]; if (sizes?.length !== 3) throw new Error("it isn't a 3D scan");
  const type = { MET_SHORT: "int16", MET_USHORT: "uint16", MET_UCHAR: "uint8", MET_CHAR: "int8", MET_INT: "int32", MET_FLOAT: "float32", MET_DOUBLE: "float64" }[field.ElementType];
  return { ...grid(toInt16(data, 0, sizes[0] * sizes[1] * sizes[2], type, !/true/i.test(field.BinaryDataByteOrderMSB || field.ElementByteOrderMSB)), sizes, [0, 1, 2].map((a) => m.slice(a * 3, a * 3 + 3).map((v) => v * step[a]))), notes: [], model: "MetaImage" };
}

// ---------- anything ----------

// files: [{name, bytes(): Promise<Uint8Array>}]. Zips are opened, folders are flattened by the caller.
export async function readScan(files, progress = () => {}) {
  const entries = []; let xml = null;
  const open = async (list, depth) => {
    for (const file of list) {
      if (/(^|\/)(__MACOSX|\.)/.test(file.name)) continue;
      const known = file.kind || (list.length < 5 || depth === 0 ? kindOf(await (file.head || file.bytes)(), file.name) : null);
      if (known !== "zip" || depth > 2) { entries.push(file); continue; }
      let zip; try { zip = await JSZip.loadAsync(await file.bytes()); } catch (error) { throw new Error(/encrypt/i.test(error.message) ? "the zip has a password; unzip it first" : "the zip is damaged"); }
      const inner = Object.values(zip.files).filter((e) => !e.dir).map((e) => ({ name: e.name, bytes: () => e.async("uint8array"), kind: /\.zip$/i.test(e.name) ? "zip" : null }));
      await open(inner, depth + 1);
    }
  };
  // Opening hundreds of loose files twice would be slow, so only a few are looked at up front.
  await open(files.length > 40 ? files.map((f) => ({ ...f, kind: /\.zip$/i.test(f.name) ? "zip" : "file" })) : files, 0);
  const tracing = entries.find((e) => /Analyses\/.*\.xml$/i.test(e.name)); if (tracing) xml = new TextDecoder().decode(await tracing.bytes());
  if (entries.length > 1 && entries.every((e) => /\.(jpe?g|png|tiff?|bmp)$/i.test(e.name))) throw singleImage(true);
  let scan = null;
  for (const entry of entries.filter((e) => /\.(nii|nii\.gz|nrrd|nhdr|mha|mhd)$/i.test(e.name) || entries.length < 5)) {
    let bytes = await entry.bytes(), kind = kindOf(bytes, entry.name); if (kind === "gzip") { bytes = await inflate(bytes, "gzip"); kind = kindOf(bytes, entry.name); }
    if (kind === "nifti") scan = readNifti(bytes); else if (kind === "nrrd") scan = await readNrrd(bytes); else if (kind === "metaimage") scan = await readMetaImage(bytes, entries);
    if (scan) break;
    if (entries.length === 1 && ((bytes[0] === 0xff && bytes[1] === 0xd8) || (bytes[0] === 0x89 && bytes[1] === 0x50))) throw singleImage();
  }
  scan ||= await readDicomVolume(entries.filter((e) => !/\.(xml|txt|pdf|html?|exe|dll|ini|inf|jpe?g|png|bmp|css|js|dat|serie)$/i.test(e.name)), progress).catch((error) => { throw /no scan was found/.test(error.message) ? new Error("no DICOM scan was found. Export it as DICOM from the scanner's software") : error; });
  const leveled = levelGrays(scan.volume, scan.trusted);
  return { volume: scan.volume, notes: scan.notes, meta: { shape: scan.shape, spacing_mm: scan.spacing?.every((n) => Number.isFinite(n) && n > 0) ? scan.spacing.map((n) => Math.round(n * 1e5) / 1e5) : null, window_center: leveled ? 1048 : scan.window?.[0] ?? 1048, window_width: leveled ? 4096 : scan.window?.[1] ?? 4096, model: scan.model, xml: scan.kept === false ? null : xml, xml_scale: scan.scale ?? 1, leveled: !!leveled } };
}

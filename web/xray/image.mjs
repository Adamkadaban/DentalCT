// Reads X-ray files into 8-bit gray, and turns the model's maps into findings. No DOM except
// decodeBitmap, so the rest runs in Node tests.

// Minimal TIFF: 8/16-bit gray or RGB, uncompressed, LZW, PackBits or Deflate strips.
export async function decodeTiff(buffer) {
  const view = new DataView(buffer), little = view.getUint16(0) === 0x4949, u16 = (o) => view.getUint16(o, little), u32 = (o) => view.getUint32(o, little);
  if (![0x4949, 0x4d4d].includes(view.getUint16(0)) || u16(2) !== 42) throw new Error("not a TIFF image");
  const tags = new Map(), at = u32(4), size = { 1: 1, 3: 2, 4: 4 };
  for (let i = 0; i < u16(at); i++) {
    const o = at + 2 + i * 12, type = u16(o + 2), count = u32(o + 4), bytes = size[type];
    if (!bytes) continue;
    const from = bytes * count <= 4 ? o + 8 : u32(o + 8);
    tags.set(u16(o), Array.from({ length: Math.min(count, 1e6) }, (_, n) => bytes === 1 ? view.getUint8(from + n) : bytes === 2 ? u16(from + n * 2) : u32(from + n * 4)));
  }
  const get = (tag, fallback) => tags.get(tag)?.[0] ?? fallback, width = get(256), height = get(257), bits = get(258, 1), samples = get(277, 1), compression = get(259, 1), photometric = get(262, 1);
  if (!width || !height || ![8, 16].includes(bits) || ![1, 3, 4].includes(samples) || get(284, 1) !== 1 || !tags.has(273) || ![0, 1, 2, 3].includes(photometric) || (photometric === 3 && (bits !== 8 || samples !== 1 || tags.get(320)?.length !== 768))) throw new Error("this kind of TIFF isn't supported; export it as PNG");
  const row = width * samples * bits / 8, data = new Uint8Array(row * height), starts = tags.get(273), lengths = tags.get(279), perStrip = get(278, height);
  for (let s = 0; s < starts.length; s++) {
    let part = new Uint8Array(buffer, starts[s], Math.min(lengths?.[s] ?? data.length, buffer.byteLength - starts[s]));
    const want = row * Math.min(perStrip, height - s * perStrip);
    if (compression === 5) part = lzw(part, want);
    else if (compression === 32773) part = packBits(part, want);
    else if (compression === 8 || compression === 32946) part = new Uint8Array(await new Response(new Blob([part]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer());
    else if (compression !== 1) throw new Error("this kind of TIFF isn't supported; export it as PNG");
    data.set(part.subarray(0, want), s * perStrip * row);
  }
  const gray = new Float32Array(width * height), wide = bits === 16, values = new DataView(data.buffer);
  for (let y = 0, p = 0; y < height; y++) {
    const last = new Array(samples).fill(0);
    for (let x = 0; x < width; x++, p++) {
      let sum = 0;
      for (let c = 0; c < samples; c++) {
        const o = y * row + (x * samples + c) * (wide ? 2 : 1); let v = wide ? values.getUint16(o, little) : data[o];
        if (get(317, 1) === 2) v = last[c] = (last[c] + v) & (wide ? 65535 : 255); // horizontal differencing
        if (c < 3) sum += v;
      }
      gray[p] = sum / Math.min(samples, 3);
    }
  }
  if (photometric === 3) { const map = tags.get(320); for (let p = 0; p < gray.length; p++) gray[p] = (map[gray[p]] + map[256 + gray[p]] + map[512 + gray[p]]) / 3 / 257; }
  if (photometric === 0) { const top = wide ? 65535 : 255; for (let p = 0; p < gray.length; p++) gray[p] = top - gray[p]; }
  return { width, height, gray };
}
function packBits(input, length) {
  const out = new Uint8Array(length);
  for (let i = 0, o = 0; i < input.length && o < length;) {
    const n = input[i++] << 24 >> 24;
    if (n >= 0) { out.set(input.subarray(i, Math.min(i + n + 1, i + length - o)), o); i += n + 1; o += n + 1; } else if (n > -128) { out.fill(input[i++], o, o + 1 - n); o += 1 - n; }
  }
  return out;
}
function lzw(input, length) {
  const out = new Uint8Array(length), table = []; let bits = 9, bit = 0, o = 0, last = null;
  const reset = () => { table.length = 258; bits = 9; last = null; };
  const entry = (code) => code < 256 ? [code] : table[code];
  reset();
  while (bit + bits <= input.length * 8 && o < length) {
    let code = 0; for (let i = 0; i < bits; i++, bit++) code = code << 1 | input[bit >> 3] >> 7 - (bit & 7) & 1;
    if (code === 257) break;
    if (code === 256) { reset(); continue; }
    const now = entry(code) || (last && [...last, last[0]]); if (!now) throw new Error("damaged TIFF image");
    for (const v of now) if (o < length) out[o++] = v;
    if (last) table.push([...last, now[0]]);
    last = now; if (table.length >= (1 << bits) - 1 && bits < 12) bits++;
  }
  return out;
}

export async function decodeBitmap(file) {
  const image = await createImageBitmap(file), canvas = new OffscreenCanvas(image.width, image.height), context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(image, 0, 0);
  const { data } = context.getImageData(0, 0, image.width, image.height), gray = new Float32Array(image.width * image.height);
  for (let p = 0; p < gray.length; p++) gray[p] = (data[p * 4] + data[p * 4 + 1] + data[p * 4 + 2]) / 3;
  return { width: image.width, height: image.height, gray };
}

// Percentile stretch over the exposed area; must match normalise() in tools/xray/data.py.
export function normalise(gray) {
  let top = 0; for (const v of gray) if (v > top) top = v;
  const step = Math.max(1, Math.floor(gray.length / 400000)), sample = []; for (let p = 0; p < gray.length; p += step) if (gray[p] > top * 0.02) sample.push(gray[p]);
  const sorted = Float32Array.from(sample.length ? sample : [0, 1]).sort(), at = (q) => sorted[Math.round(q * (sorted.length - 1))], low = at(0.005), span = Math.max(at(0.995) - low, 1e-6);
  const out = new Uint8Array(gray.length); for (let p = 0; p < out.length; p++) out[p] = Math.max(0, Math.min(1, (gray[p] - low) / span)) * 255;
  return out;
}

// The models learned from teeth at one size: a whole small film 1400 px long, a whole panoramic 3480 px wide
// (WIDTH and PANORAMIC_WIDTH in tools/xray/data.py). size: how long this picture is, in whole films. Of a
// whole panoramic, only the band holding the teeth is read, and its size is that of the part inside its margins. Returns {panoramic, factor, area: [x0, y0, x1, y1]}.
export function readingPlan(width, height, panoramic, size = 1, [left, top, right, bottom] = [0, 0, width, height]) {
  const framed = panoramic && (right - left < width || bottom - top < height), long = framed ? Math.max(right - left, bottom - top) : Math.max(width, height), films = Math.abs(Math.log2(size)) < (framed ? FRAMED : SURE) ? 1 : Math.min(2.5, Math.max(0.2, size));
  if (panoramic && films > 0.8) return { panoramic, factor: 3480 * films / long, area: [0.152, 0.22, 0.848, 0.88].map((f, i) => Math.round(i % 2 ? top + f * (bottom - top) : left + f * (right - left))) };
  return { panoramic, factor: (panoramic ? 3480 : 1400) * films / long, area: [0, 0, width, height] };
}
// The part of a picture inside its empty margins: [x0, y0, x1, y1]. Some clinics export panoramics with wide
// black ones, perhaps with an R and an L in them. Narrow ones don't count. Must match content() in tools/xray/data.py.
export function content(image, width, height) {
  const empty = (n, across, at) => { // how many lines from the edge on look like the first one
    let shade = 0, k = 0; for (let j = 0; j < across; j++) shade += at(0, j) / across;
    for (; k < n; k++) { let busy = 0; for (let j = 0; j < across; j++) if (Math.abs(at(k, j) - shade) > 6) busy++; if (busy > across * 0.04) break; }
    return k;
  };
  const pixel = (x, y) => image[y * width + x], part = [empty(width, height, pixel), empty(height, width, (y, x) => pixel(x, y)), width - empty(width, height, (x, y) => pixel(width - 1 - x, y)), height - empty(height, width, (y, x) => pixel(x, height - 1 - y))], [w, h] = [part[2] - part[0], part[3] - part[1]];
  return w > width * 0.3 && h > height * 0.3 && (w < width * 0.9 || h < height * 0.9) ? part : [0, 0, width, height];
}
export function cut(image, width, [x0, y0, x1, y1]) {
  const out = new Uint8Array((x1 - x0) * (y1 - y0)); for (let y = y0; y < y1; y++) out.set(image.subarray(y * width + x0, y * width + x1), (y - y0) * (x1 - x0)); return out;
}
const SURE = 0.2, FRAMED = 0.5; // smaller differences than this (15%) are within the guess's own error, so the usual size stays. A panoramic with margins is nearly always a whole one, and there the guess is 14% off on average

// What a picture shows, before it is read: screenshots and crops come in any shape and size.
// image: normalised gray. weights: kind.bin, trained by tools/xray/kind.py.
const SIDE = 192;
export function kindInput(image, width, height) {
  const long = Math.max(width, height), W = Math.max(1, Math.round(SIDE * width / long)), H = Math.max(1, Math.round(SIDE * height / long)), out = new Float32Array(2 * SIDE * SIDE);
  const from = (n, i, size) => Math.floor(i * size / n), to = (n, i, size) => Math.max(from(n, i + 1, size), from(n, i, size) + 1); let sum = 0, square = 0;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const x0 = from(W, x, width), x1 = to(W, x, width), y0 = from(H, y, height), y1 = to(H, y, height); let total = 0;
    for (let b = y0; b < y1; b++) for (let a = x0; a < x1; a++) total += image[b * width + a];
    const v = total / ((x1 - x0) * (y1 - y0)); out[y * SIDE + x] = v; out[SIDE * SIDE + y * SIDE + x] = 1; sum += v; square += v * v;
  }
  const n = W * H, mean = sum / n, spread = Math.sqrt(Math.max(0, square / n - mean ** 2)) + 1e-3;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) out[y * SIDE + x] = (out[y * SIDE + x] - mean) / spread;
  return out;
}
// Returns {panoramic, size: [as a small film, as a panoramic]}.
export function lookAt(image, width, height, weights) {
  let at = 0, map = kindInput(image, width, height), side = SIDE, from = 2;
  for (const to of [12, 24, 36, 48, 72, 96]) {
    const kernel = weights.subarray(at, at += to * from * 9), bias = weights.subarray(at, at += to), half = side >> 1, next = new Float32Array(to * half * half);
    for (let c = 0; c < to; c++) for (let y = 0; y < half; y++) for (let x = 0; x < half; x++) {
      let v = bias[c]; const left = x ? 0 : 1, top = y ? 0 : 1;
      for (let k = 0; k < from; k++) for (let j = top; j < 3; j++) for (let i = left; i < 3; i++) v += kernel[((c * from + k) * 3 + j) * 3 + i] * map[(k * side + 2 * y + j - 1) * side + 2 * x + i - 1];
      next[(c * half + y) * half + x] = v > 0 ? v : 0;
    }
    map = next; side = half; from = to;
  }
  const n = side * side, features = new Float32Array(2 * from), row = weights.subarray(at, at += 6 * from), bias = weights.subarray(at);
  for (let c = 0; c < from; c++) for (let p = c * n; p < (c + 1) * n; p++) { features[c] += map[p] / n; features[from + c] = Math.max(features[from + c], map[p]); }
  const [score, small, wide] = [0, 1, 2].map((o) => features.reduce((sum, f, i) => sum + f * row[o * 2 * from + i], bias[o])); return { panoramic: score > 0, score, size: [2 ** small, 2 ** wide] };
}
// 16-bit floats, which not every browser reads by itself.
export const halfFloats = (buffer) => Float32Array.from(new Uint16Array(buffer), (h) => { const e = h >> 10 & 31, m = h & 1023; return (h & 0x8000 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -14 * m / 1024); });

// Halves an image by averaging 2x2 blocks until `factor` is above one half, so that shrinking a
// large scan averages its noise away instead of sampling it.
export function preshrink(image, width, height, factor) {
  let scale = 1;
  while (factor * scale <= 0.5) {
    const w = width >> 1, h = height >> 1, half = new Uint8Array(w * h);
    for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p++) { const q = 2 * y * width + 2 * x; half[p] = (image[q] + image[q + 1] + image[q + width] + image[q + width + 1] + 2) >> 2; }
    image = half; width = w; height = h; scale *= 2;
  }
  return { image, width, height, scale };
}

// Cavities only exist on teeth; this also cuts the map along the gap between touching teeth.
// Must match on_teeth() in tools/xray/data.py. Both maps are 0..255.
export function onTeeth(caries, teeth) {
  return caries.map((v, p) => Math.round(v * Math.max(0, Math.min(1, (teeth[p] - 127.5) / 76.5))));
}

// Raw model maps to what the page shows: cavities on teeth only, and one kind per restoration.
// Must match settle() in tools/xray/data.py. maps: {caries, tooth, filling, crown, implant, ...}
export function settle(maps) {
  const { filling, crown, implant } = maps, caries = onTeeth(maps.caries, maps.tooth);
  const keep = (own, a, b) => own.map((v, p) => v >= a[p] && v >= b[p] ? v : 0);
  return { ...maps, caries, filling: keep(filling, crown, implant), crown: keep(crown, filling, implant), implant: keep(implant, filling, crown) };
}

// The model sometimes calls part of a filling a crown, or the other way round. A mark that mostly borders
// a bigger one of the other kind joins it. Changes maps and returns the marks that are left.
export function absorb(found, maps, width) {
  const kinds = ["filling", "crown"], marks = found.filter((m) => kinds.includes(m.kind)).sort((a, b) => a.pixels.length - b.pixels.length), gone = new Set();
  for (const small of marks) {
    const other = kinds[1 - kinds.indexOf(small.kind)], own = new Set(small.pixels); let rim = 0; const touching = new Map(), owner = new Map();
    for (const m of marks) if (m.kind === other && !gone.has(m) && m.pixels.length > small.pixels.length && m.box[0] <= small.box[2] && m.box[2] >= small.box[0] && m.box[1] <= small.box[3] && m.box[3] >= small.box[1]) for (const p of m.pixels) owner.set(p, m);
    if (!owner.size) continue;
    for (const p of small.pixels) for (const q of [p - 1, p + 1, p - width, p + width]) if (!own.has(q)) { rim++; const m = owner.get(q); if (m) touching.set(m, (touching.get(m) || 0) + 1); }
    const [best, n] = [...touching].sort((a, b) => b[1] - a[1])[0] || []; if (!best || n < rim * 0.5) continue;
    for (const p of small.pixels) { maps[other][p] = Math.max(maps[other][p], maps[small.kind][p]); maps[small.kind][p] = 0; best.pixels.push(p); }
    best.peak = Math.max(best.peak, small.peak); best.box = best.box.map((v, i) => (i < 2 ? Math.min : Math.max)(v, small.box[i])); gone.add(small);
  }
  return found.filter((m) => !gone.has(m));
}

// A dark area at a root tip has to touch a tooth and can't be the film's white frame or torn packet edge.
// Works on cells of about 8 pixels at the model's scale. Must match at_roots() in tools/xray/evaluate.py.
export function atRoots(marks, map, tooth, image, width, height, factor) {
  const g = Math.max(1, Math.round(8 / factor)), w = Math.ceil(width / g), h = Math.ceil(height / g), teeth = new Uint8Array(w * h), sum = new Float32Array(w * h), count = new Uint32Array(w * h);
  for (let y = 0, p = 0; y < height; y++) for (let x = 0; x < width; x++, p++) { const c = Math.floor(y / g) * w + Math.floor(x / g); sum[c] += image[p]; count[c]++; if (tooth[p] > 127) teeth[c] = 1; }
  const white = (c) => !teeth[c] && sum[c] >= 235 * count[c], frame = new Uint8Array(w * h), queue = [];
  for (let c = 0; c < w * h; c++) { const x = c % w, y = (c - x) / w; if ((!x || !y || x === w - 1 || y === h - 1) && white(c)) { frame[c] = 1; queue.push(c); } }
  for (const c of queue) { const x = c % w; for (const q of [x ? c - 1 : c, x < w - 1 ? c + 1 : c, c - w, c + w]) if (q >= 0 && q < w * h && !frame[q] && white(q)) { frame[q] = 1; queue.push(q); } }
  const wide = (cells, r) => { const out = new Uint8Array(w * h); for (let c = 0; c < w * h; c++) if (cells[c]) { const x = c % w, y = (c - x) / w; for (let b = Math.max(0, y - r); b <= Math.min(h - 1, y + r); b++) for (let a = Math.max(0, x - r); a <= Math.min(w - 1, x + r); a++) out[b * w + a] = 1; } return out; };
  const near = wide(teeth, 2), rim = wide(frame, 4);
  return marks.filter((m) => {
    let all = 0, touching = 0, framed = 0; for (const p of m.pixels) if (map[p] >= m.peak * 127.5) { const x = p % width, c = Math.floor((p - x) / width / g) * w + Math.floor(x / g); all++; touching += near[c]; framed += rim[c]; }
    return touching > all * 0.05 && framed < all * 0.3;
  });
}

// Marks in a 0..255 map, strongest first: {peak 0..1, box, pixels}. Pixels are added from the
// strongest down. Two growing marks that meet stay separate when the map dips below `dip` of the
// weaker peak between them. Must match findings() in tools/xray/evaluate.py.
export function regions(map, width, height, low, least, dip = 0.7) {
  const order = []; for (let p = 0; p < map.length; p++) if (map[p] >= low) order.push(p);
  order.sort((a, b) => map[b] - map[a] || a - b);
  const owner = new Int32Array(map.length).fill(-1), root = [], marks = [], find = (i) => { while (root[i] !== i) i = root[i]; return i; };
  for (const p of order) {
    const x = p % width, y = (p - x) / width, near = [];
    for (let b = Math.max(0, y - 1); b <= Math.min(height - 1, y + 1); b++) for (let a = Math.max(0, x - 1); a <= Math.min(width - 1, x + 1); a++) { const o = owner[b * width + a]; if (o >= 0) { const i = find(o); if (!near.includes(i)) near.push(i); } }
    if (!near.length) { owner[p] = marks.length; root.push(marks.length); marks.push({ peak: map[p], pixels: [p] }); continue; }
    near.sort((a, b) => marks[b].peak - marks[a].peak || a - b); const [first, ...rest] = near;
    for (const i of rest) if (map[p] >= dip * marks[i].peak || marks[i].pixels.length < least) { root[i] = first; for (const q of marks[i].pixels) marks[first].pixels.push(q); }
    owner[p] = first; marks[first].pixels.push(p);
  }
  return marks.filter((m, i) => root[i] === i && m.pixels.length >= least).map(({ peak, pixels }) => {
    let x0 = width, x1 = 0, y0 = height, y1 = 0; for (const p of pixels) { const x = p % width, y = (p - x) / width; x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
    return { peak: peak / 255, box: [x0, y0, x1 + 1, y1 + 1], pixels };
  }).sort((a, b) => b.peak - a.peak);
}

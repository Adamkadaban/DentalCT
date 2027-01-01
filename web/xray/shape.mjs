// Turns a finding into a clean outline. The model says what it is and roughly where; the picture says
// where the edge is. Metal is traced along its own brightness edge, cavities stop at the edge of the
// tooth and at fillings, and every curve is smoothed along its length. No DOM, so it runs in Node tests.

// Lengths are in pixels at the model's scale (35 per mm on small films). blur: how much of the map's
// texture to ignore. curve: smoothing along the outline. edge: how much the picture may move the edge.
// open: spikes and strands thinner than twice this are cut off. close: gaps narrower than that are filled.
const STYLE = {
  caries: { blur: 3, curve: 6, edge: 0, level: 0.5, open: 3 },
  lesion: { blur: 7, curve: 18, edge: 0, level: 0.5, open: 16 },
  impacted: { blur: 3, curve: 9, edge: 0.4, level: 0.5, close: 6, open: 8 },
  stump: { blur: 2, curve: 6, edge: 0.4, level: 0.5, close: 4, open: 4 },
  filling: { blur: 1.5, curve: 4, edge: 0.75, level: 0.6, close: 5, open: 6 },
  crown: { blur: 1.5, curve: 5, edge: 0.75, level: 0.6, close: 5, open: 7 },
  root_filling: { blur: 1.5, curve: 5, edge: 0.6, level: 0.55, close: 3, open: 1.5 },
  implant: { blur: 1.5, curve: 3, edge: 0.75, level: 0.6, close: 3, open: 3 },
};
const METAL = ["filling", "crown", "implant"], MARGIN = 30;

function blur(field, w, h, sigma) {
  if (sigma < 0.3) return field;
  const reach = Math.ceil(sigma * 2.5), kernel = Float32Array.from({ length: reach + 1 }, (_, i) => Math.exp(-(i ** 2) / (2 * sigma * sigma))), total = kernel.reduce((sum, v, i) => sum + (i ? 2 : 1) * v, 0);
  const pass = (from, along, step, lines, next) => {
    const to = new Float32Array(from.length), line = new Float32Array(along + 2 * reach);
    for (let l = 0; l < lines; l++) {
      for (let i = 0; i < along; i++) line[reach + i] = from[l * next + i * step];
      line.fill(line[reach], 0, reach); line.fill(line[reach + along - 1], reach + along);
      for (let i = 0; i < along; i++) { const c = i + reach; let sum = kernel[0] * line[c]; for (let k = 1; k <= reach; k++) sum += kernel[k] * (line[c - k] + line[c + k]); to[l * next + i * step] = sum / total; }
    }
    return to;
  };
  return pass(pass(field, w, 1, h, w), h, w, w, 1);
}
// Squared distance from every cell to the nearest one that is `on` (Felzenszwalb and Huttenlocher).
function distance(mask, w, h, on = 1) {
  const far = 1e9, out = new Float32Array(w * h), f = new Float32Array(w), v = new Int32Array(w), z = new Float32Array(w + 1), gap = new Float32Array(w).fill(far);
  for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p++) out[p] = gap[x] = !mask[p] === !on ? 0 : gap[x] + 1;
  gap.fill(far); for (let y = h - 1, p = w * h - 1; y >= 0; y--) for (let x = w - 1; x >= 0; x--, p--) { gap[x] = out[p] ? gap[x] + 1 : 0; const d = Math.min(out[p], gap[x]); out[p] = d < far ? d * d : far; }
  for (let y = 0; y < h; y++) {
    const at = y * w; for (let x = 0; x < w; x++) f[x] = out[at + x];
    let k = 0; v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
    for (let q = 1; q < w; q++) { let s; do { const p = v[k]; s = (f[q] + q * q - f[p] - p * p) / (2 * q - 2 * p); } while (s <= z[k] && --k >= 0); v[++k] = q; z[k] = s; z[k + 1] = Infinity; }
    for (let q = 0, i = 0; q < w; q++) { while (z[i + 1] < q) i++; out[at + q] = (q - v[i]) ** 2 + f[v[i]]; }
  }
  return out;
}
const where = (field, test) => { const out = new Uint8Array(field.length); for (let p = 0; p < out.length; p++) if (test(field[p])) out[p] = 1; return out; };
const grown = (mask, w, h, r) => r > 0 ? where(distance(mask, w, h), (d) => d <= r * r) : mask;
const shrunk = (mask, w, h, r) => r > 0 ? where(distance(mask, w, h, 0), (d) => d > r * r) : mask;
// Where something bright really ends: each pixel is compared with the brightness just inside and just
// outside of it. Where the two hardly differ, the model's own edge stays.
function traced(chance, gray, w, h, unit, trust) {
  if (!chance.some((v) => v >= 0.1 && v <= 0.95)) return chance; // no edge here
  const inside = chance.map((v) => v > 0.75 ? 1 : 0), outside = chance.map((v) => v < 0.25 ? 1 : 0), local = (weight) => {
    const sum = blur(gray.map((v, p) => v * weight[p]), w, h, 9 * unit), n = blur(weight, w, h, 9 * unit); return [sum, n];
  };
  const [inSum, inN] = local(inside), [outSum, outN] = local(outside);
  return chance.map((v, p) => {
    if (inN[p] < 0.01 || outN[p] < 0.01 || v < 0.1 || v > 0.95) return v;
    const bright = inSum[p] / inN[p], dark = outSum[p] / outN[p], share = trust * Math.max(0, Math.min(1, (bright - dark - 8) / 25));
    return v * (1 - share) + share * Math.max(0, Math.min(1, (gray[p] - dark) / Math.max(1, bright - dark)));
  });
}

// Closed curves where field crosses level, as lists of points. Insides are on the right.
export function contours(field, w, h, level) {
  const value = (x, y) => x < 0 || y < 0 || x >= w || y >= h ? 0 : field[y * w + x], next = new Map(), points = new Map();
  const cross = (x, y, down) => {
    const key = ((y + 1) * (w + 2) + x + 1) * 2 + down;
    if (!points.has(key)) { const a = value(x, y), b = down ? value(x, y + 1) : value(x + 1, y), f = (level - a) / (b - a); points.set(key, down ? [x, y + f] : [x + f, y]); }
    return key;
  };
  const EDGES = [[], [3, 0], [0, 1], [3, 1], [1, 2], [3, 0, 1, 2], [0, 2], [3, 2], [2, 3], [2, 0], [0, 1, 2, 3], [2, 1], [1, 3], [1, 0], [0, 3]];
  for (let y = -1; y < h; y++) for (let x = -1; x < w; x++) {
    const code = +(value(x, y) >= level) | (value(x + 1, y) >= level) << 1 | (value(x + 1, y + 1) >= level) << 2 | (value(x, y + 1) >= level) << 3; if (!code || code === 15) continue;
    const side = [() => cross(x, y, 0), () => cross(x + 1, y, 1), () => cross(x, y + 1, 0), () => cross(x, y, 1)], e = EDGES[code]; for (let i = 0; i < e.length; i += 2) next.set(side[e[i]](), side[e[i + 1]]());
  }
  const loops = [];
  while (next.size) { const [start] = next.keys(), loop = []; let at = start; while (next.has(at)) { loop.push(points.get(at)); const to = next.get(at); next.delete(at); at = to; } loops.push(loop); }
  return loops;
}
// Positive for outer curves, negative for holes.
export const area = (loop) => loop.reduce((sum, [x, y], i) => { const [a, b] = loop[(i + 1) % loop.length]; return sum + a * y - x * b; }, 0) / 2;

// Evenly spaced points, then a moving average along the curve. Applied as 2G - GG, which smooths
// without shrinking the shape.
function smoothed(loop, spacing, sigma) {
  const lengths = loop.map(([x, y], i) => { const [a, b] = loop[(i + 1) % loop.length]; return Math.hypot(a - x, b - y); }), total = lengths.reduce((a, b) => a + b, 0), count = Math.max(12, Math.round(total / spacing)), even = [];
  for (let i = 0, at = 0, k = 0; i < count; i++) { const want = i * total / count; while (k < loop.length - 1 && at + lengths[k] < want) at += lengths[k++]; const f = lengths[k] ? (want - at) / lengths[k] : 0, [x, y] = loop[k], [a, b] = loop[(k + 1) % loop.length]; even.push([x + (a - x) * f, y + (b - y) * f]); }
  const s = Math.min(sigma / (total / count), count / 10), reach = Math.ceil(s * 2.5), kernel = Array.from({ length: 2 * reach + 1 }, (_, i) => Math.exp(-((i - reach) ** 2) / (2 * s * s))), sum = kernel.reduce((a, b) => a + b, 0);
  const average = (pts) => pts.map((_, i) => { let x = 0, y = 0; for (let k = -reach; k <= reach; k++) { const p = pts[((i + k) % count + count) % count], g = kernel[k + reach] / sum; x += p[0] * g; y += p[1] * g; } return [x, y]; });
  const once = average(even), twice = average(once); return once.map(([x, y], i) => [2 * x - twice[i][0], 2 * y - twice[i][1]]);
}

// film: {image, maps, width, height, factor}. mark: {kind, peak, box, pixels}. Returns closed curves in
// image pixels, largest first; holes run the other way round.
export function shapeOf({ image, maps, width, height, factor }, mark) {
  const style = STYLE[mark.kind], step = Math.max(1, Math.round(0.8 / factor)), unit = 1 / (factor * step), pad = Math.ceil(MARGIN / factor / step) * step;
  const x0 = Math.max(0, mark.box[0] - pad), y0 = Math.max(0, mark.box[1] - pad), w = Math.max(2, Math.floor((Math.min(width, mark.box[2] + pad) - x0) / step)), h = Math.max(2, Math.floor((Math.min(height, mark.box[3] + pad) - y0) / step));
  const shrink = (get) => { const out = new Float32Array(w * h), n = step * step; for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p++) { let sum = 0; for (let j = 0; j < step; j++) for (let i = 0; i < step; i++) sum += get((y0 + y * step + j) * width + x0 + x * step + i); out[p] = sum / n; } return out; };
  const own = new Uint8Array(w * h); for (const q of mark.pixels) { const x = Math.floor((q % width - x0) / step), y = Math.floor((Math.floor(q / width) - y0) / step); if (x < w && y < h) own[y * w + x] = 1; }
  const near = blur(Float32Array.from(own), w, h, unit), map = maps[mark.kind], top = mark.peak * 255, raw = shrink((q) => map[q]);
  // Neighbouring marks of the same kind keep out of each other's way.
  let chance = blur(raw.map((v, p) => near[p] > 0.02 ? Math.min(1, v / top) : 0), w, h, style.blur * unit);
  const gray = blur(shrink((q) => image[q]), w, h, 0.8 * unit);
  if (style.edge) chance = traced(chance, gray, w, h, unit, style.edge);
  let surface = null;
  if (mark.kind === "caries") {
    const tooth = traced(blur(shrink((q) => maps.tooth[q] / 255), w, h, 0.6 * unit), gray, w, h, unit, 0.6), metal = traced(blur(shrink((q) => Math.max(...METAL.map((k) => maps[k][q])) / 255), w, h, unit), gray, w, h, unit, 0.6);
    chance = chance.map((v, p) => Math.min(v, tooth[p], 1 - metal[p])); surface = { off: where(tooth, (v) => v < 0.5), metal };
  }
  let mask = where(chance, (v) => v >= style.level);
  if (!mask.some(Boolean)) { // smoothing wiped out a thin mark: draw it as the model gave it
    chance = raw.map((v, p) => near[p] > 0.02 ? Math.min(1, v / top, surface ? 1 - surface.off[p] : 1, surface ? 1 - surface.metal[p] : 1) : 0); mask = where(chance, (v) => v >= style.level);
  }
  if (surface) {
    // Decay between teeth starts at the surface, so a mark that stops just short of it is carried on to it.
    const reach = 13 * unit, close = distance(mask, w, h), joined = shrunk(grown(mask.map((v, p) => v | surface.off[p]), w, h, reach), w, h, reach);
    mask = mask.map((v, p) => v || (joined[p] && !surface.off[p] && surface.metal[p] < 0.5 && close[p] < reach * reach) ? 1 : 0);
  }
  const { open = 0, close = 0 } = style, before = mask; mask = shrunk(grown(mask, w, h, close * unit), w, h, close * unit);
  for (let r = open * unit; r > 0.4; r /= 2) { const cut = grown(shrunk(mask, w, h, r), w, h, r); if (cut.some(Boolean)) { mask = cut; break; } } // small marks keep their size
  // Edges the picture gave stay exact; the ones made here are a pixel soft.
  const soft = blur(Float32Array.from(mask), w, h, 0.8 * unit), keep = grown(mask, w, h, 1.5 * unit); chance = chance.map((v, p) => !keep[p] ? 0 : mask[p] === before[p] ? v : style.level * 2 * soft[p]);
  let loops = contours(chance, w, h, style.level), largest = Math.max(0, ...loops.map(area));
  if (!largest) { loops = contours(chance, w, h, Math.max(0.05, chance.reduce((a, b) => Math.max(a, b), 0) * 0.5)); largest = Math.max(0, ...loops.map(area)); }
  return loops.filter((l) => area(l) > largest * 0.12 || (style.edge && area(l) < -largest * 0.15)).sort((a, b) => Math.abs(area(b)) - Math.abs(area(a)))
    .map((loop) => smoothed(loop, unit, style.curve * unit).map(([x, y]) => [x0 + (x + 0.5) * step, y0 + (y + 0.5) * step]));
}

// Turns raw model output into the anatomy the viewer draws: smooth per-tooth probability fields
// (not voxel labels), cleaned teeth, pulp assigned to teeth, joined canals and an upper/lower map.
// Fields are 0..255; a boundary is where a field crosses 127.5. Arrays are z,y,x.
import { MODELS, modelGrid, yielder, CLASS_TO_LABEL, TOOTH_INFO, numberingWarning } from "./autoseg.mjs?v=20261231c";

export const EDGE = 127.5, LEFT_CANAL = 240, RIGHT_CANAL = 241;
const JAW_LOWER = 1, JAW_UPPER = 2;
const product = (shape) => shape.reduce((a, b) => a * b, 1);

// Packs plain labels (older results files, CPU runs) as certain predictions.
export const packLabels = (labels) => Uint32Array.from(labels, (l) => l | 0xff0000);
// Pulp probability (0..255) from packed two-class output.
export function pulpProbability(top) {
  const out = new Uint8Array(top.length);
  for (let i = 0; i < top.length; i++) { const v = top[i]; out[i] = (v & 255) === 1 ? (v >>> 16) & 255 : ((v >>> 8) & 255) === 1 ? v >>> 24 : 0; }
  return out;
}

// Trilinear sampler over a grid field: at(z, y, x) in grid coordinates, 0 outside the box.
export function fieldSampler({ data, origin = [0, 0, 0], shape: [Z, Y, X] }) {
  const [oz, oy, ox] = origin, value = (k, j, i) => k < 0 || j < 0 || i < 0 || k >= Z || j >= Y || i >= X ? 0 : data[(k * Y + j) * X + i];
  return (z, y, x) => {
    z -= oz; y -= oy; x -= ox;
    const k = Math.floor(z), j = Math.floor(y), i = Math.floor(x), c = z - k, b = y - j, a = x - i;
    if (k < -1 || j < -1 || i < -1 || k >= Z || j >= Y || i >= X) return 0;
    const row = (kk, jj) => value(kk, jj, i) * (1 - a) + value(kk, jj, i + 1) * a;
    return (row(k, j) * (1 - b) + row(k, j + 1) * b) * (1 - c) + (row(k + 1, j) * (1 - b) + row(k + 1, j + 1) * b) * c;
  };
}

// Applies combine(previous, current, next) along x, then y, then z; edges repeat.
function alongAxes(data, [Z, Y, X], create, combine) {
  let from = data, to;
  for (const [n, stride] of [[X, 1], [Y, X], [Z, X * Y]]) {
    to = create(data.length);
    for (let block = 0; block < data.length; block += n * stride) for (let i = 0; i < n; i++) {
      const row = block + i * stride, before = i ? stride : 0, after = i < n - 1 ? stride : 0;
      for (let p = row; p < row + stride; p++) to[p] = combine(from[p - before], from[p], from[p + after]);
    }
    from = to;
  }
  return from;
}
// Separable [1 2 1]/4 smoothing: turns hard voxel steps into a surface without moving flat walls.
export const smooth = (data, shape) => {
  const wide = alongAxes(data, shape, (n) => new Float32Array(n), (a, b, c) => (a + 2 * b + c) / 4), out = new Uint8Array(wide.length);
  for (let p = 0; p < out.length; p++) out[p] = wide[p] + 0.5;
  return out;
};
export const dilate = (data, shape) => alongAxes(data, shape, (n) => new Uint8Array(n), (a, b, c) => a > b ? (a > c ? a : c) : b > c ? b : c);

// 6- or 26-connected flood over cells where test(index) holds; visits each reachable index once.
function flood(seeds, [Z, Y, X], test, seen, diagonal = false) {
  const queue = seeds.slice();
  for (const s of queue) seen[s] = 1;
  for (let head = 0; head < queue.length; head++) {
    const p = queue[head], k = Math.floor(p / (Y * X)), j = Math.floor(p / X) % Y, i = p % X;
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const steps = Math.abs(dz) + Math.abs(dy) + Math.abs(dx);
      if (!steps || (!diagonal && steps > 1)) continue;
      const a = k + dz, b = j + dy, c = i + dx;
      if (a < 0 || b < 0 || c < 0 || a >= Z || b >= Y || c >= X) continue;
      const q = (a * Y + b) * X + c;
      if (!seen[q] && test(q)) { seen[q] = 1; queue.push(q); }
    }
  }
  return queue;
}

function largestPiece(test, shape) {
  const n = product(shape), seen = new Uint8Array(n), out = new Uint8Array(n);
  let best = [];
  for (let p = 0; p < n; p++) if (!seen[p] && test(p)) { const piece = flood([p], shape, test, seen); if (piece.length > best.length) best = piece; }
  for (const p of best) out[p] = 1;
  return out;
}

// Keeps a tooth's main piece (and any piece at least a quarter its size) and fills enclosed
// cavities: the model often leaves pulp chambers of upper teeth unlabelled.
export function cleanTooth(mask, shape) {
  const seen = new Uint8Array(mask.length), pieces = [];
  for (let p = 0; p < mask.length; p++) if (mask[p] && !seen[p]) pieces.push(flood([p], shape, (q) => mask[q], seen));
  if (!pieces.length) return { mask, count: 0, removed: [] };
  const largest = Math.max(...pieces.map((c) => c.length)), out = new Uint8Array(mask.length), removed = [];
  for (const piece of pieces) if (piece.length * 4 >= largest) for (const p of piece) out[p] = 1; else removed.push(...piece);
  const [Z, Y, X] = shape, border = [], outside = new Uint8Array(mask.length);
  for (let p = 0; p < out.length; p++) {
    const k = Math.floor(p / (Y * X)), j = Math.floor(p / X) % Y, i = p % X;
    if (!out[p] && (!k || !j || !i || k === Z - 1 || j === Y - 1 || i === X - 1)) border.push(p);
  }
  flood(border, shape, (q) => !out[q], outside);
  let count = 0;
  for (let p = 0; p < out.length; p++) { if (!outside[p]) out[p] = 1; count += out[p]; }
  return { mask: out, count, removed };
}

// Canal voxels: confident ones, extended through connected low-confidence stretches (>= 5%),
// which joins segments where the canal wall is faint. Pieces much smaller than the main one are dropped.
export function joinCanal(probability, shape, { core = 128, reach = 14, minimum = 40, highest = Infinity } = {}) {
  const seen = new Uint8Array(probability.length), out = new Uint8Array(probability.length); let pieces = [];
  for (let p = 0; p < probability.length; p++) if (!seen[p] && probability[p] >= core) pieces.push(flood([p], shape, (q) => probability[q] >= reach, seen, true));
  if (highest < Infinity) { const plane = shape[1] * shape[2]; pieces = pieces.filter((piece) => piece.reduce((sum, p) => sum + Math.floor(p / plane), 0) / piece.length <= highest); }
  const least = Math.max(minimum, ...pieces.map((piece) => piece.length * 0.2));
  for (const piece of pieces) if (piece.length >= least) for (const q of piece) out[q] = 1;
  return out;
}

// Tall scans reach the skull, where the model sometimes "finds" teeth. Teeth sit within 22 mm of
// each other, so a group that is apart from the main one and high above it isn't teeth.
// Returns the labels without them, and the height between the jaws (null without teeth).
export function dropStrays(teeth, shape, spacing) {
  const [, Y, X] = shape, seen = new Uint8Array(teeth.length), pieces = [], isTooth = (p) => { const id = CLASS_TO_LABEL[teeth[p] & 255]; return id > 0 && id <= 32; };
  for (let p = 0; p < teeth.length; p++) if (!seen[p] && isTooth(p)) {
    const cells = flood([p], shape, isTooth, seen); if (cells.length * spacing ** 3 < 20) continue;
    const center = [0, 0, 0]; for (const q of cells) { center[0] += Math.floor(q / (Y * X)); center[1] += Math.floor(q / X) % Y; center[2] += q % X; }
    pieces.push({ cells, center: center.map((c) => c / cells.length), group: null });
  }
  if (!pieces.length) return { teeth, level: null };
  // Touching teeth come as one big piece, so pieces are compared by their closest sampled voxels.
  const points = pieces.map(({ cells }) => cells.filter((_, i) => i % Math.max(1, Math.floor(cells.length / 400)) === 0).map((q) => [Math.floor(q / (Y * X)), Math.floor(q / X) % Y, q % X])), reach = (22 / spacing) ** 2, groups = [];
  const near = (a, b) => points[a].some((p) => points[b].some((q) => (p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2 < reach));
  pieces.forEach((piece, i) => {
    if (piece.group) return; const group = piece.group = [i]; groups.push(group);
    for (let h = 0; h < group.length; h++) pieces.forEach((other, j) => { if (!other.group && near(group[h], j)) { other.group = group; group.push(j); } });
  });
  const bulk = (group) => group.reduce((n, i) => n + pieces[i].cells.length, 0), main = groups.reduce((a, b) => bulk(b) > bulk(a) ? b : a), level = main.reduce((s, i) => s + pieces[i].center[0] * pieces[i].cells.length, 0) / bulk(main);
  const stray = groups.filter((g) => g !== main).flat().filter((i) => pieces[i].center[0] > level + 25 / spacing); if (!stray.length) return { teeth, level };
  const kept = teeth.slice(); for (const i of stray) for (const p of pieces[i].cells) kept[p] = 0;
  return { teeth: kept, level };
}

// A tilted, slightly bent surface through points [y, x, height, weight], as a function of (y, x). Points far
// from the others count little.
function surface(points, Y, X) {
  const at = (y, x) => [1, (y - Y / 2) / 50, (x - X / 2) / 50, ((y - Y / 2) / 50) ** 2, ((x - X / 2) / 50) ** 2], n = 5; let fit = null, weight = points.map((p) => p[3]);
  const height = (y, x) => at(y, x).reduce((sum, t, k) => sum + t * fit[k], 0);
  for (let round = 0; round < 20; round++) {
    const m = Array.from({ length: n }, (_, a) => Float64Array.from({ length: n + 1 }, (_, b) => a === b ? 1e-3 : 0));
    points.forEach(([y, x, v], i) => { const t = at(y, x); for (let a = 0; a < n; a++) { for (let b = 0; b < n; b++) m[a][b] += weight[i] * t[a] * t[b]; m[a][n] += weight[i] * t[a] * v; } });
    for (let a = 0; a < n; a++) for (let b = 0; b < n; b++) if (b !== a) { const f = m[b][a] / m[a][a]; for (let k = a; k <= n; k++) m[b][k] -= f * m[a][k]; }
    fit = m.map((row, a) => row[n] / row[a]); weight = points.map(([y, x, v, w]) => w / (1 + ((v - height(y, x)) / 3) ** 2));
  }
  return height;
}
// The model calls metal crowns and bridges just that, so a crowned tooth would end at its neck. This gives
// the metal to the teeth under it. Upper and lower crowns touch, so it is first split where the jaws meet: a
// surface through the biting ends of the natural teeth. With fewer than four of those near, a piece stays as
// it is, and so do implants and the middle of a bridge, where there is no tooth. Returns packed labels.
export function joinCrowns(teeth, shape, spacing) {
  const [Z, Y, X] = shape, S = Y * X, n = teeth.length, isMetal = (p) => { const c = teeth[p] & 255; return c === 8 || c === 9; }, toothAt = (p) => { const id = CLASS_TO_LABEL[teeth[p] & 255]; return id <= 32 ? id : 0; };
  const metal = []; for (let p = 0; p < n; p++) if (isMetal(p)) metal.push(p); if (!metal.length) return teeth;
  const sides = (p) => { const i = p % X, j = Math.floor(p / X) % Y, out = []; if (i) out.push(p - 1); if (i < X - 1) out.push(p + 1); if (j) out.push(p - X); if (j < Y - 1) out.push(p + X); if (p >= S) out.push(p - S); if (p < n - S) out.push(p + S); return out; };
  // Every tooth: seen from above, its size at each height, and how much metal it touches.
  const all = new Map();
  for (let p = 0; p < n; p++) { const id = toothAt(p); if (!id) continue; let t = all.get(id); if (!t) all.set(id, t = { flat: new Uint8Array(S), rows: new Uint32Array(Z), size: 0, touch: 0 }); t.flat[p % S] = 1; t.rows[Math.floor(p / S)]++; t.size++; }
  for (const p of metal) for (const q of sides(p)) { const t = all.get(toothAt(q)); if (t) t.touch++; }
  const ends = [];
  for (const [id, t] of all) {
    if (t.size * spacing ** 3 < 150) continue; const step = id <= 16 ? 1 : -1; let k = step > 0 ? 0 : Z - 1, left = t.size * 0.01, y = 0, x = 0, m = 0; for (; (left -= t.rows[k]) > 0;) k += step;
    for (let q = 0; q < S; q++) if (t.flat[q]) { y += Math.floor(q / X); x += q % X; m++; } ends.push([y / m, x / m, k, t.touch * spacing ** 2 < 6 ? 1 : 0.1]);
  }
  if (ends.length < 6) return teeth;
  const bite = surface(ends, Y, X), natural = ends.filter(([y, x, k, w]) => w === 1 && Math.abs(k - bite(y, x)) * spacing <= 3), upper = new Uint8Array(n), seen = new Uint8Array(n), owner = new Uint8Array(n);
  const spread = (start, done, same) => { const piece = [start]; done[start] = 1; for (const p of piece) for (const q of sides(p)) if (!done[q] && isMetal(q) && same(q)) { done[q] = 1; piece.push(q); } return piece; }, whole = new Uint8Array(n);
  for (const start of metal) if (!whole[start]) { // what sticks out a little across the bite still belongs to the rest
    const piece = spread(start, whole, () => true); let up = 0; for (const p of piece) if (Math.floor(p / S) > bite(Math.floor(p / X) % Y, p % X)) { upper[p] = 1; up++; }
    const share = up / piece.length; if (share < 0.2 || share > 0.8) for (const p of piece) upper[p] = share > 0.5 ? 1 : 0;
  }
  for (const start of metal) if (!seen[start]) {
    const jaw = upper[start], piece = spread(start, seen, (q) => upper[q] === jaw); if (piece.length * spacing ** 3 < 5) continue;
    const flat = new Uint8Array(S); for (const p of piece) flat[p % S] = 1; const spots = []; for (let q = 0; q < S; q++) if (flat[q]) spots.push([q, Math.floor(q / X), q % X]);
    if (natural.filter(([y, x]) => spots.some(([, j, i]) => Math.hypot(j - y, i - x) * spacing < 20)).length < 4) continue;
    const under = []; for (const [id, t] of all) if ((id <= 16) === !!jaw && t.size * spacing ** 3 >= 100) { let both = 0, own = 0; for (let q = 0; q < S; q++) if (t.flat[q]) { own++; both += flat[q]; } if (both * spacing ** 2 >= 4 && (both >= own * 0.4 || both >= spots.length * 0.6)) under.push([id, t.flat]); }
    // Each spot goes to the nearest of them. A single crown can be much wider than what is left of its tooth.
    const wide = Math.hypot(...[1, 2].map((a) => Math.max(...spots.map((v) => v[a])) - Math.min(...spots.map((v) => v[a])))) * spacing, reach = (under.length === 1 && wide < 15 ? Infinity : 3) / spacing, best = new Float32Array(S).fill(Infinity), whose = new Uint8Array(S);
    for (const [id, own] of under) { const cells = []; for (let q = 0; q < S; q++) if (own[q]) cells.push([Math.floor(q / X), q % X]); for (const [q, j, i] of spots) { let d = Infinity; for (const [b, a] of cells) d = Math.min(d, (b - j) ** 2 + (a - i) ** 2); if (d < best[q]) { best[q] = d; whose[q] = id; } } }
    for (const p of piece) if (best[p % S] <= reach * reach) owner[p] = whose[p % S];
  }
  const out = teeth.slice(), label = Array.from({ length: 33 }, (_, id) => CLASS_TO_LABEL.indexOf(id)), named = (c) => c === 8 || c === 9;
  for (let p = 0; p < n; p++) {
    const v = teeth[p], first = named(v & 255), second = named((v >>> 8) & 255); if (!first && !second) continue;
    const id = owner[p] || (first ? 0 : sides(p).map((q) => owner[q]).find(Boolean)); if (!id) continue;
    out[p] = (v & 0xffff0000 | (second ? label[id] : (v >>> 8) & 255) << 8 | (first ? label[id] : v & 255)) >>> 0;
  }
  return out;
}

// fov: the scanned cylinder {center: [x, y], radius} in voxels, to flag teeth it cuts through.
// teeth: packed top-two values on the teeth grid. pulp: probability on the pulp grid, or null.
export async function buildAnatomy({ shape, spacing, teeth, pulp = null, stop = null, fov = null }) {
  const breathe = yielder(stop), axes = modelGrid(MODELS.teeth, shape, spacing), size = axes.map((g) => g.size), [Z, Y, X] = size, n = Z * Y * X;
  const ratio = spacing.map((s) => MODELS.teeth.spacing / s), toGrid = (zyx) => zyx.map((v, a) => v / ratio[a]);
  const voxel = MODELS.teeth.spacing ** 3, tidy = dropStrays(teeth, size, MODELS.teeth.spacing); teeth = joinCrowns(tidy.teeth, size, MODELS.teeth.spacing);

  // Boxes around each tooth's voxels, padded by two so cleaning and smoothing see the outside.
  const boxes = new Map();
  for (let k = 0, p = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++, p++) {
    const id = CLASS_TO_LABEL[teeth[p] & 255];
    if (!id || id > 32) continue;
    let b = boxes.get(id);
    if (!b) boxes.set(id, b = { min: [k, j, i], max: [k, j, i] });
    if (k < b.min[0]) b.min[0] = k; if (k > b.max[0]) b.max[0] = k;
    if (j < b.min[1]) b.min[1] = j; if (j > b.max[1]) b.max[1] = j;
    if (i < b.min[2]) b.min[2] = i; if (i > b.max[2]) b.max[2] = i;
  }
  const ids = new Uint8Array(n), any = new Uint8Array(n), list = [];
  for (const [id, b] of boxes) {
    await breathe();
    const origin = b.min.map((v) => Math.max(0, v - 2)), end = b.max.map((v, a) => Math.min(size[a], v + 3)), box = end.map((v, a) => v - origin[a]);
    const mask = new Uint8Array(product(box)), chance = new Float32Array(mask.length), flat = new Int32Array(mask.length);
    for (let k = 0, q = 0; k < box[0]; k++) for (let j = 0; j < box[1]; j++) for (let i = 0; i < box[2]; i++, q++) {
      const p = ((origin[0] + k) * Y + origin[1] + j) * X + origin[2] + i, v = teeth[p];
      flat[q] = p; mask[q] = CLASS_TO_LABEL[v & 255] === id ? 1 : 0;
      chance[q] = (mask[q] ? (v >>> 16) & 255 : 0) + (CLASS_TO_LABEL[(v >>> 8) & 255] === id ? v >>> 24 : 0);
    }
    const clean = cleanTooth(mask, box);
    if (clean.count * voxel < 20) continue;
    for (const q of clean.removed) chance[q] = 0;
    for (let q = 0; q < mask.length; q++) if (clean.mask[q]) { chance[q] = mask[q] ? Math.max(chance[q], EDGE + 1) : 255; ids[flat[q]] = id; } else if (chance[q] > EDGE) chance[q] = EDGE - 1;
    const field = smooth(chance.map((v) => Math.min(255, v)), box);
    for (let q = 0; q < mask.length; q++) any[flat[q]] = Math.min(255, any[flat[q]] + field[q]);
    const crop = [0, 1, 2].map((a) => { const lo = Math.max(0, Math.floor((b.min[a] - 0.5) * ratio[a]) - 10), hi = Math.min(shape[a], Math.ceil((b.max[a] + 0.5) * ratio[a]) + 11); return [lo, hi - lo]; });
    const touchesEdge = b.min.some((v, a) => v <= 1 && a > 0) || b.max.some((v, a) => v >= size[a] - 2 && a > 0) || b.min[0] === 0 || b.max[0] === Z - 1;
    let sum = [0, 0, 0], outer = 0;
    for (let q = 0; q < mask.length; q++) if (clean.mask[q]) { sum[0] += Math.floor(flat[q] / (Y * X)); sum[1] += Math.floor(flat[q] / X) % Y; sum[2] += flat[q] % X;
      if (fov) outer = Math.max(outer, Math.hypot(flat[q] % X * ratio[2] - fov.center[0], Math.floor(flat[q] / X) % Y * ratio[1] - fov.center[1])); }
    list.push({ ...TOOTH_INFO.get(id), field: { origin, shape: box, data: field }, crop: { origin_zyx: crop.map((c) => c[0]), shape: crop.map((c) => c[1]) },
      center: sum.map((s, a) => Math.min(shape[a] - 1, Math.round(s / clean.count * ratio[a]))), volume_mm3: clean.count * voxel, cut: touchesEdge || (!!fov && outer > fov.radius - 1 / spacing[2]) });
  }
  list.sort((a, b) => a.universal - b.universal);

  // Canals.
  await breathe();
  const canal = new Uint8Array(n), canalCore = new Uint8Array(n), side = new Uint8Array(n);
  for (const [cls, code] of [[3, LEFT_CANAL], [4, RIGHT_CANAL]]) {
    const chance = new Uint8Array(n);
    for (let p = 0; p < n; p++) { const v = teeth[p]; chance[p] = (v & 255) === cls ? (v >>> 16) & 255 : ((v >>> 8) & 255) === cls ? v >>> 24 : 0; }
    const mask = joinCanal(chance, size, { highest: tidy.level === null ? Infinity : tidy.level + 12 / MODELS.teeth.spacing }); // the canal runs below the teeth
    for (let p = 0; p < n; p++) if (mask[p]) { canal[p] = 255; side[p] = code; if (chance[p] >= 128) canalCore[p] = 255; }
    await breathe();
  }
  const canalField = canal.some(Boolean) ? smooth(canal, size) : canal;

  // Upper/lower jaw for every voxel: nearest labelled structure, spread outward breadth-first.
  // The model calls scraps of cheekbone "lower jaw", so only its largest piece counts as that.
  const jaw = new Uint8Array(n), queue = new Int32Array(n), mandible = largestPiece((p) => (teeth[p] & 255) === JAW_LOWER, size);
  let head = 0, tail = 0;
  for (let p = 0; p < n; p++) {
    const c = teeth[p] & 255, id = ids[p];
    const which = id ? id <= 16 ? 2 : 1 : c === JAW_UPPER || c === 5 || c === 6 ? 2 : mandible[p] || side[p] ? 1 : 0;
    if (which) { jaw[p] = which; queue[tail++] = p; }
  }
  while (head < tail) {
    const p = queue[head++], i = p % X, j = Math.floor(p / X) % Y, w = jaw[p];
    if ((head & 0xffff) === 0) await breathe();
    if (i && !jaw[p - 1]) { jaw[p - 1] = w; queue[tail++] = p - 1; }
    if (i < X - 1 && !jaw[p + 1]) { jaw[p + 1] = w; queue[tail++] = p + 1; }
    if (j && !jaw[p - X]) { jaw[p - X] = w; queue[tail++] = p - X; }
    if (j < Y - 1 && !jaw[p + X]) { jaw[p + X] = w; queue[tail++] = p + X; }
    if (p >= Y * X && !jaw[p - Y * X]) { jaw[p - Y * X] = w; queue[tail++] = p - Y * X; }
    if (p < n - Y * X && !jaw[p + Y * X]) { jaw[p + Y * X] = w; queue[tail++] = p + Y * X; }
  }
  const upper = new Uint8Array(n);
  for (let p = 0; p < n; p++) upper[p] = jaw[p] === 2 ? 255 : 0;

  // Where hard tissue can be: jaws, teeth and restorations grown by 1 mm. Lets the 3D view drop
  // scatter noise that is as bright as bone.
  await breathe();
  const hard = new Uint8Array(n);
  for (let p = 0; p < n; p++) { const c = teeth[p] & 255; if (ids[p] || c === JAW_LOWER || c === JAW_UPPER || (c >= 8 && c <= 10)) hard[p] = 255; }
  { // 255 inside, about half in the 1 mm margin around it
    const core = smooth(hard, size); await breathe();
    const wide = smooth(dilate(dilate(hard, size), size), size); await breathe();
    for (let p = 0; p < n; p++) hard[p] = Math.round(wide[p] * 0.6 + core[p] * 0.4);
  }

  // Pulp: each predicted voxel belongs to the tooth it lies in, or the nearest one within 1.5 mm;
  // anything farther from a tooth is dropped.
  let pulpMap = null;
  if (pulp) {
    const pAxes = modelGrid(MODELS.pulp, shape, spacing), pSize = pAxes.map((g) => g.size), owner = new Uint8Array(pulp.length), data = pulp.slice();
    const look = pAxes.map((g, a) => Int32Array.from({ length: g.size }, (_, o) => Math.min(size[a] - 1, Math.max(0, Math.round(g.source[o] / ratio[a])))));
    const R = 3;
    for (let k = 0, p = 0; k < pSize[0]; k++) {
      await breathe();
      for (let j = 0; j < pSize[1]; j++) for (let i = 0; i < pSize[2]; i++, p++) {
        if (data[p] < 13) { data[p] = 0; continue; }
        const [z, y, x] = [look[0][k], look[1][j], look[2][i]];
        let id = ids[(z * Y + y) * X + x], best = R * R + 1;
        if (!id) for (let dz = -R; dz <= R; dz++) for (let dy = -R; dy <= R; dy++) for (let dx = -R; dx <= R; dx++) {
          const d = dz * dz + dy * dy + dx * dx, a = z + dz, b = y + dy, c = x + dx;
          if (d >= best || a < 0 || b < 0 || c < 0 || a >= Z || b >= Y || c >= X) continue;
          const near = ids[(a * Y + b) * X + c];
          if (near) { id = near; best = d; }
        }
        if (id) owner[p] = id; else data[p] = 0;
      }
    }
    // Pulp grid coordinate of a full-resolution voxel: (q + 0.5) * size / n - 0.5.
    pulpMap = { data, owner, shape: pSize, toGrid: (zyx) => zyx.map((v, a) => (v + 0.5) * pSize[a] / shape[a] - 0.5) };
  }

  const byId = new Map(list.map((t) => [t.id, t]));
  return {
    warning: numberingWarning(list), teeth: list, tooth: (id) => byId.get(id), hasPulp: !!pulp, hasCanal: canal.some(Boolean),
    grid: { shape: size, ratio, toGrid }, ids, any, canal: canalField, canalCore, canalSide: side, upper, hard, pulp: pulpMap,
    sources: { teeth: "TotalSegmentator", pulp: pulp ? "TAPSeg" : "not found yet" },
    // Tooth at a full-resolution voxel (0 = none).
    toothAt(k, j, i) {
      const z = Math.min(Z - 1, Math.round(k / ratio[0])), y = Math.min(Y - 1, Math.round(j / ratio[1])), x = Math.min(X - 1, Math.round(i / ratio[2]));
      return ids[(z * Y + y) * X + x];
    },
  };
}

// Finds teeth on this device: model-grid resampling, patch tiling and tooth numbering.
// Pure functions (no DOM) so they run in Node tests; inference lives in segment-worker.js and the
// anatomy the viewer shows is built from its output in anatomy.mjs.

// Both are ONNX conversions of public nnU-Net checkpoints (see models/NOTICE.md).
// grid "corner": first voxel centres aligned (nibabel resample_to_output); "center": nnU-Net resize.
// flipYX: the teeth model reads scans reoriented to RAS, i.e. our y and x reversed.
// cpuTile/cpuStep: tiling on the CPU. smallTile: low-memory fallback (about half the memory; teeth
// accuracy drops slightly, median Dice 0.977 -> 0.959 on the reference scan). trim: see tileStarts.
// gpuTiles: largest first; the next one is used only if the GPU runs out of memory.
// macs: multiply-adds per voxel of a tile, for time estimates.
export const MODELS = {
  teeth: { url: "./models/teeth.onnx", sha256: "1fb95af8d1d4b813cd7c3a86cbebf9dee58ab0dd884715f11ffd4cd8ea1b4649", bytes: 61638926, patch: [64, 160, 160], spacing: 0.5, grid: "corner", flipYX: true, macs: 230336,
    cpuTile: [64, 160, 160], cpuStep: 0.5, gpuTiles: [[64, 160, 160], [32, 160, 160]], gpuStep: 0.5, trim: 8, smallTile: [32, 160, 160] },
  pulp: { url: "./models/pulp.onnx", sha256: "fcb3ea513802c1f636c0c26d103039ce47b4d47b7631e7e23e935296c7b35e27", bytes: 61630423, patch: [80, 160, 192], spacing: 0.3, grid: "center", flipYX: false, macs: 227900,
    cpuTile: [48, 160, 192], cpuStep: 1, gpuTiles: [[80, 160, 192], [48, 160, 192], [48, 128, 128]], gpuStep: 0.5, trim: 8, smallTile: [48, 128, 128] },
};

// Long loops hand control back every ~40 ms so the page stays responsive (setTimeout, not
// requestAnimationFrame, so work continues in a background tab).
export function yielder(stop = null) {
  let last = performance.now();
  return async () => {
    if (performance.now() - last > 40) { await new Promise((r) => setTimeout(r, 0)); last = performance.now(); }
    if (stop?.()) throw Object.assign(new Error("cancelled"), { cancelled: true });
  };
}
const roundHalfEven = (v) => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : f % 2 ? f + 1 : f; };

// Per-axis model grid: shape, source coordinate of each model voxel, and full voxel -> model voxel.
export function modelGrid(model, shape, spacing) {
  return shape.map((n, a) => {
    const ratio = model.spacing / spacing[a];
    const size = model.grid === "corner" ? Math.floor((n - 1) / ratio + 1e-6) + 1 : Math.max(1, roundHalfEven(n / ratio));
    const source = new Float32Array(size), lookup = new Int32Array(n);
    for (let o = 0; o < size; o++) source[o] = model.grid === "corner" ? o * ratio : (o + 0.5) * n / size - 0.5;
    for (let q = 0; q < n; q++) {
      const o = model.grid === "corner" ? Math.round(q / ratio) : Math.round((q + 0.5) * size / n - 0.5);
      lookup[q] = Math.min(size - 1, Math.max(0, o));
    }
    return { size, source, lookup };
  });
}

// Trilinear resample to the model grid, then z-score (nnU-Net ZScoreNormalization, no mask).
export async function resampleForModel(volume, shape, grid, flipYX, stop = null) {
  const breathe = yielder(stop);
  const [Z, Y, X] = shape, [gz, gy, gx] = grid, out = new Float32Array(gz.size * gy.size * gx.size);
  const axis = (g, n, flip) => {
    const i0 = new Int32Array(g.size), i1 = new Int32Array(g.size), w = new Float32Array(g.size);
    for (let o = 0; o < g.size; o++) {
      const s = Math.min(n - 1, Math.max(0, g.source[flip ? g.size - 1 - o : o])), f = Math.floor(s);
      i0[o] = f; i1[o] = Math.min(n - 1, f + 1); w[o] = s - f;
    }
    return { i0, i1, w };
  };
  const az = axis(gz, Z, false), ay = axis(gy, Y, flipYX), ax = axis(gx, X, flipYX);
  let sum = 0, squares = 0, p = 0;
  for (let k = 0; k < gz.size; k++) {
    await breathe();
    const z0 = az.i0[k] * Y * X, z1 = az.i1[k] * Y * X, wz = az.w[k];
    for (let j = 0; j < gy.size; j++) {
      const y0 = ay.i0[j] * X, y1 = ay.i1[j] * X, wy = ay.w[j];
      const a = z0 + y0, b = z0 + y1, c = z1 + y0, d = z1 + y1;
      for (let i = 0; i < gx.size; i++, p++) {
        const x0 = ax.i0[i], x1 = ax.i1[i], wx = ax.w[i];
        const v00 = volume[a + x0] + (volume[a + x1] - volume[a + x0]) * wx, v01 = volume[b + x0] + (volume[b + x1] - volume[b + x0]) * wx;
        const v10 = volume[c + x0] + (volume[c + x1] - volume[c + x0]) * wx, v11 = volume[d + x0] + (volume[d + x1] - volume[d + x0]) * wx;
        const v0 = v00 + (v01 - v00) * wy, v1 = v10 + (v11 - v10) * wy, v = v0 + (v1 - v0) * wz;
        out[p] = v; sum += v; squares += v * v;
      }
    }
  }
  const mean = sum / out.length, std = Math.max(Math.sqrt(Math.max(0, squares / out.length - mean * mean)), 1e-8);
  for (let q = 0; q < out.length; q++) out[q] = (out[q] - mean) / std;
  return out;
}

// nnU-Net sliding-window starts along one axis. `flush` ("low"/"high") is used when the axis is only
// slightly larger than a tile (by <= trim voxels) and one edge has no bone or teeth: a single tile
// flush with the other edge replaces two nearly identical ones. Tiles must stay flush with any edge
// that has anatomy, or predictions there degrade (see tools/bench_tiles.py).
export function tileStarts(size, patch, step, trim = 0, flush = null) {
  if (size <= patch) return [0];
  if (flush && size - patch <= trim) return [flush === "low" ? 0 : size - patch];
  const count = Math.ceil((size - patch) / (patch * step)) + 1;
  return Array.from({ length: count }, (_, i) => Math.round(i * (size - patch) / (count - 1)));
}

// Each voxel takes its label from the tile whose centre is nearest along every axis: the same tile
// that maximises nnU-Net's separable Gaussian weight. Returns per-axis owning tile indices.
// Which edge of each axis can be dropped: an edge slab with (almost) no voxels above the 98th
// percentile of the z-scored input has no bone or teeth. Returns per-axis "low" | "high" | null.
export function edgeFlush(input, shape, region, patch, trim, slab = 8) {
  const [Z, Y, X] = shape, origin = region?.origin || [0, 0, 0], size = region?.size || shape;
  const sample = new Float32Array(Math.min(input.length, 200000));
  for (let i = 0; i < sample.length; i++) sample[i] = input[Math.floor(i * input.length / sample.length)];
  sample.sort();
  const threshold = sample[Math.floor(sample.length * 0.98)];
  const dense = (axis, from, to) => {
    let hits = 0, count = 0;
    const lo = origin.slice(), hi = origin.map((o, a) => o + size[a]);
    lo[axis] = origin[axis] + from; hi[axis] = origin[axis] + to;
    for (let k = lo[0]; k < hi[0]; k += 2) for (let j = lo[1]; j < hi[1]; j += 2) for (let i = lo[2]; i < hi[2]; i += 2) {
      count++; if (input[(k * Y + j) * X + i] >= threshold) hits++;
    }
    return count ? hits / count : 0;
  };
  return size.map((n, axis) => {
    if (n <= patch[axis] || n - patch[axis] > trim) return null;
    const low = dense(axis, 0, slab), high = dense(axis, n - slab, n);
    return low < 0.001 && high >= 0.001 ? "high" : high < 0.001 && low >= 0.001 ? "low" : null;
  });
}

export function tileOwners(size, patch, starts) {
  const owner = new Int16Array(size);
  for (let c = 0; c < size; c++) {
    let best = -1, distance = Infinity;
    starts.forEach((s, t) => {
      if (c < s || c >= s + patch) return;
      const d = Math.abs(c - (s + (patch - 1) / 2));
      if (d < distance) { distance = d; best = t; }
    });
    owner[c] = best;
  }
  return owner;
}

export function unflipYX(labels, [Z, Y, X]) {
  const out = new labels.constructor(labels.length);
  for (let k = 0; k < Z; k++) for (let j = 0; j < Y; j++) {
    const src = (k * Y + (Y - 1 - j)) * X, dst = (k * Y + j) * X;
    for (let i = 0; i < X; i++) out[dst + i] = labels[src + X - 1 - i];
  }
  return out;
}

// TotalSegmentator teeth classes: 11-42 teeth (FDI order below), +35 = that tooth's pulp, 3/4 canals.
const FDI = [11, 12, 13, 14, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 41, 42, 43, 44, 45, 46, 47, 48];
const TYPES = ["central incisor", "lateral incisor", "canine", "first premolar", "second premolar", "first molar", "second molar", "third molar"];
const SIDES = { 1: "upper right", 2: "upper left", 3: "lower left", 4: "lower right" };
const COLORS = ["#61c9d2", "#7fa8f0", "#b2a1ed", "#e596ac", "#9dcd86"];
export const universal = (fdi) => { const q = Math.floor(fdi / 10), n = fdi % 10; return q === 1 ? 9 - n : q === 2 ? 8 + n : q === 3 ? 25 - n : 24 + n; };
export const CLASS_TO_LABEL = (() => {
  const table = new Uint8Array(256);
  FDI.forEach((fdi, i) => { table[11 + i] = universal(fdi); table[46 + i] = universal(fdi); });
  table[3] = 240; table[4] = 241;
  return table;
})();
export const TOOTH_INFO = new Map(FDI.map((fdi) => {
  const u = universal(fdi), anatomy = `${SIDES[Math.floor(fdi / 10)]} ${TYPES[fdi % 10 - 1]}`;
  return [u, { id: u, universal: u, fdi, anatomy, name: `#${u} · ${anatomy}`, color: COLORS[u % COLORS.length] }];
}));

// Pulp only matters inside teeth: the pulp model runs on the teeth's bounding box (+3 mm) only.
export function pulpRegion(teeth, shape, spacing) {
  const tGrid = modelGrid(MODELS.teeth, shape, spacing), pGrid = modelGrid(MODELS.pulp, shape, spacing);
  const lo = [Infinity, Infinity, Infinity], hi = [-1, -1, -1], [, ty, tx] = tGrid.map((g) => g.size);
  for (let p = 0; p < teeth.length; p++) {
    const c = teeth[p] & 255;
    if (c < 11 || c > 42) continue;
    const k = Math.floor(p / (ty * tx)), j = Math.floor(p / tx) % ty, i = p % tx;
    if (k < lo[0]) lo[0] = k; if (k > hi[0]) hi[0] = k;
    if (j < lo[1]) lo[1] = j; if (j > hi[1]) hi[1] = j;
    if (i < lo[2]) lo[2] = i; if (i > hi[2]) hi[2] = i;
  }
  if (hi[0] < 0) return null;
  const origin = [], size = [];
  for (let a = 0; a < 3; a++) {
    const ratio = MODELS.teeth.spacing / spacing[a], n = shape[a], N = pGrid[a].size, margin = Math.round(3 / MODELS.pulp.spacing);
    const toPulp = (full) => (full + 0.5) * N / n - 0.5;
    const from = Math.max(0, Math.floor(toPulp((lo[a] - 0.5) * ratio)) - margin), to = Math.min(N, Math.ceil(toPulp((hi[a] + 0.5) * ratio)) + margin + 1);
    origin.push(from); size.push(to - from);
  }
  return { origin, size };
}

// Patient-right teeth (Universal 1-8, 25-32) must lie toward lower x (LPS: x grows to the left) and
// upper teeth (1-16) above lower ones. A failure means the numbering can't be trusted for this scan.
export function numberingWarning(teeth) {
  const centre = (t, a) => t.crop.origin_zyx[a] + t.crop.shape[a] / 2;
  const mean = (list, a) => list.reduce((s, t) => s + centre(t, a), 0) / list.length;
  const right = teeth.filter((t) => t.universal <= 8 || t.universal >= 25), left = teeth.filter((t) => t.universal > 8 && t.universal < 25);
  const upper = teeth.filter((t) => t.universal <= 16), lower = teeth.filter((t) => t.universal > 16);
  if (right.length && left.length && mean(right, 2) >= mean(left, 2)) return "Tooth numbering looks mirrored left/right for this scan; treat tooth numbers with caution.";
  if (upper.length && lower.length && mean(upper, 0) <= mean(lower, 0)) return "Upper and lower teeth look swapped for this scan; treat tooth numbers with caution.";
  return "";
}

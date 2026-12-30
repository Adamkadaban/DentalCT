// Measurements of predicted structures. All are estimates from a 0.5 mm model: report them rounded.
const surface = (field) => {
  const { data, shape: [Z, Y, X], origin } = field, inside = (k, j, i) => k >= 0 && j >= 0 && i >= 0 && k < Z && j < Y && i < X && data[(k * Y + j) * X + i] > 127, out = [];
  for (let k = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++) if (inside(k, j, i)
    && !(inside(k - 1, j, i) && inside(k + 1, j, i) && inside(k, j - 1, i) && inside(k, j + 1, i) && inside(k, j, i - 1) && inside(k, j, i + 1))) out.push([k + origin[0], j + origin[1], i + origin[2]]);
  return out;
};

// Longest direction of the tooth (unit z,y,x) and its extent in mm along it.
export function toothLength(tooth, spacing) {
  const points = surface(tooth.field), n = points.length;
  if (n < 10) return null;
  const mean = [0, 1, 2].map((a) => points.reduce((s, p) => s + p[a], 0) / n), C = Array.from({ length: 3 }, () => [0, 0, 0]);
  for (const p of points) for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) C[a][b] += (p[a] - mean[a]) * (p[b] - mean[b]);
  let axis = [1, 0.1, 0.1];
  for (let i = 0; i < 60; i++) { const v = C.map((row) => row[0] * axis[0] + row[1] * axis[1] + row[2] * axis[2]), l = Math.hypot(...v) || 1; axis = v.map((x) => x / l); }
  let low = Infinity, high = -Infinity;
  for (const p of points) { const d = p.reduce((s, v, a) => s + (v - mean[a]) * axis[a], 0); low = Math.min(low, d); high = Math.max(high, d); }
  return { axis, mm: (high - low + 1) * spacing };
}

// Shortest gap in mm between a tooth's surface and the predicted canal, or null beyond `reach` mm.
// Uses only confident canal voxels: the faint ones that join its pieces would make it look closer.
export function canalGap(tooth, anatomy, spacing, reach = 12) {
  const [Z, Y, X] = anatomy.grid.shape, { origin, shape } = tooth.field, pad = Math.ceil(reach / spacing), canal = [];
  for (let k = Math.max(0, origin[0] - pad); k < Math.min(Z, origin[0] + shape[0] + pad); k++) for (let j = Math.max(0, origin[1] - pad); j < Math.min(Y, origin[1] + shape[1] + pad); j++) for (let i = Math.max(0, origin[2] - pad); i < Math.min(X, origin[2] + shape[2] + pad); i++) if (anatomy.canalCore[(k * Y + j) * X + i] > 127) canal.push([k, j, i]);
  if (!canal.length) return null;
  let best = Infinity;
  for (const a of surface(tooth.field)) for (const b of canal) { const d = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2; if (d < best) best = d; }
  // Centre-to-centre distance minus the half voxel each surface extends past its centre.
  const gap = Math.max(0, (Math.sqrt(best) - 1) * spacing);
  return gap <= reach ? gap : null;
}

// Typical cheek-side direction [x, y] of a tooth in the arch (x grows to the patient's left, y to
// the back), for scans without a traced arch.
export function cheekSide(universal) {
  const upper = universal <= 16, right = upper ? universal <= 8 : universal >= 25, place = upper ? (right ? 9 - universal : universal - 8) : right ? universal - 24 : 25 - universal;
  const angle = [8, 24, 45, 64, 74, 83, 88, 92][place - 1] * Math.PI / 180;
  return [(right ? -1 : 1) * Math.sin(angle), -Math.cos(angle)];
}

// Cheek-side silhouette of a tooth for the chart: largest field value along `outward` (x, y).
export function silhouette(tooth, outward) {
  const { data, shape: [Z, Y, X] } = tooth.field, l = Math.hypot(...outward) || 1, tangent = [-outward[1] / l, outward[0] / l];
  const corners = [[0, 0], [X, 0], [0, Y], [X, Y]].map(([i, j]) => i * tangent[0] + j * tangent[1]), low = Math.floor(Math.min(...corners)), columns = Math.ceil(Math.max(...corners)) - low + 1, field = new Uint8Array(columns * Z);
  for (let k = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++) {
    const v = data[(k * Y + j) * X + i]; if (!v) continue;
    const c = Math.round(i * tangent[0] + j * tangent[1]) - low, p = (Z - 1 - k) * columns + c; if (v > field[p]) field[p] = v;
  }
  // Trim to the outline.
  let c0 = columns, c1 = 0, r0 = Z, r1 = 0;
  for (let r = 0; r < Z; r++) for (let c = 0; c < columns; c++) if (field[r * columns + c] > 127) { c0 = Math.min(c0, c); c1 = Math.max(c1, c); r0 = Math.min(r0, r); r1 = Math.max(r1, r); }
  const w = c1 - c0 + 1, h = r1 - r0 + 1, trimmed = new Uint8Array(Math.max(0, w * h));
  for (let r = 0; r < h; r++) for (let c = 0; c < w; c++) trimmed[r * w + c] = field[(r + r0) * columns + c + c0];
  return { field: trimmed, columns: w, rows: h };
}

// Outlines of teeth, pulp and canals where a flat section cuts the anatomy fields.
// A section maps image pixels to voxels: voxel = base + u * du + v * dv (z,y,x). `scale` is each voxel
// side in pixels, given when that isn't 1, so that du * scale and dv * scale have length 1.
import { fieldSampler, EDGE } from "./anatomy.mjs?v=20270101d";
import { outline } from "./view2d.mjs?v=20270101d";

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const crossed = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

export function planeSection(plane, index, [z]) {
  if (plane === "axial") return { base: [index, 0, 0], du: [0, 0, 1], dv: [0, 1, 0] };
  if (plane === "coronal") return { base: [z - 1, index, 0], du: [0, 0, 1], dv: [-1, 0, 0] };
  return { base: [z - 1, 0, index], du: [0, 1, 0], dv: [-1, 0, 0] };
}

// Freely angled section, size x size square pixels around voxel `center` (z,y,x), moved `depth` mm
// along its normal. turn 0, tilt 0 is a sagittal view. A pixel is as wide as the smallest voxel side,
// so angles and lengths stay true when voxels aren't cubes.
export function obliqueSection(center, turn, tilt, depth, size, spacing) {
  const a = turn * Math.PI / 180, e = tilt * Math.PI / 180, normal = [Math.sin(e), Math.cos(e) * Math.sin(a), Math.cos(e) * Math.cos(a)];
  const du = [0, Math.cos(a), -Math.sin(a)], dv = crossed(du, normal).map((v) => v * -1);
  const pixel = Math.min(...spacing), scale = spacing.map((s) => s / pixel), steps = (v) => v.map((n, i) => n / scale[i]);
  return { base: center.map((c, i) => c + (normal[i] * depth / pixel - (du[i] + dv[i]) * size / 2) / scale[i]), du: steps(du), dv: steps(dv), scale };
}

// Part of the image covered by a voxel box, or null when the section misses it.
function extent(section, low, high, width, height) {
  const scale = section.scale || [1, 1, 1], stretch = (v) => v.map((n, a) => n * scale[a]), across = stretch(section.du), down = stretch(section.dv), normal = crossed(across, down), range = [[Infinity, -Infinity], [Infinity, -Infinity], [Infinity, -Infinity]];
  for (let c = 0; c < 8; c++) {
    const d = stretch([0, 1, 2].map((a) => (c >> a & 1 ? high[a] : low[a]) - section.base[a]));
    [across, down, normal].forEach((axis, i) => { const t = dot(d, axis); range[i][0] = Math.min(range[i][0], t); range[i][1] = Math.max(range[i][1], t); });
  }
  if (range[2][0] > 0 || range[2][1] < 0) return null;
  const u0 = Math.max(0, Math.floor(range[0][0])), u1 = Math.min(width, Math.ceil(range[0][1])), v0 = Math.max(0, Math.floor(range[1][0])), v1 = Math.min(height, Math.ceil(range[1][1]));
  return u1 > u0 && v1 > v0 ? [u0, v0, u1, v1] : null;
}
function trace(section, [u0, v0, u1, v1], step, sample) {
  const columns = Math.floor((u1 - u0) / step) + 1, rows = Math.floor((v1 - v0) / step) + 1, field = new Float32Array(columns * rows), { base, du, dv } = section;
  for (let r = 0, p = 0; r < rows; r++) for (let c = 0; c < columns; c++, p++) {
    const u = u0 + c * step, v = v0 + r * step;
    field[p] = sample(base[0] + u * du[0] + v * dv[0], base[1] + u * du[1] + v * dv[1], base[2] + u * du[2] + v * dv[2]);
  }
  // Pixel centres sit half a pixel in from the pixel's corner.
  return outline(field, columns, rows, EDGE, u0 + 0.5, v0 + 0.5, step);
}

export function sectionOutlines(anatomy, section, width, height, step = 2) {
  const { ratio } = anatomy.grid, out = { teeth: [], pulp: [], canal: null };
  for (const tooth of anatomy.teeth) {
    const { origin, shape } = tooth.field, box = extent(section, origin.map((o, a) => o * ratio[a]), origin.map((o, a) => (o + shape[a]) * ratio[a]), width, height);
    if (!box) continue;
    const at = (tooth.sampler ||= fieldSampler(tooth.field)), path = trace(section, box, step, (z, y, x) => at(z / ratio[0], y / ratio[1], x / ratio[2]));
    if (path) out.teeth.push({ tooth, path });
    if (path && anatomy.pulp) {
      // Boxes of neighbouring teeth overlap, so take only the pulp assigned to this tooth.
      const { owner, shape: [Z, Y, X], toGrid } = anatomy.pulp, pulp = (anatomy.pulp.sampler ||= fieldSampler(anatomy.pulp)), near = (v, n) => Math.min(n - 1, Math.max(0, Math.round(v)));
      const map = trace(section, box, step, (z, y, x) => { const g = toGrid([z, y, x]), o = owner[(near(g[0], Z) * Y + near(g[1], Y)) * X + near(g[2], X)]; return o && o !== tooth.id ? 0 : pulp(...g); });
      if (map) out.pulp.push({ tooth, path: map });
    }
  }
  if (anatomy.hasCanal) {
    const box = anatomy.canalBox ||= bounds(anatomy.canal, anatomy.grid.shape), at = (anatomy.canalSampler ||= fieldSampler({ data: anatomy.canal, shape: anatomy.grid.shape }));
    const area = extent(section, box[0].map((o, a) => o * ratio[a]), box[1].map((o, a) => o * ratio[a]), width, height);
    if (area) out.canal = trace(section, area, step, (z, y, x) => at(z / ratio[0], y / ratio[1], x / ratio[2]));
  }
  return out;
}
function bounds(data, [Z, Y, X]) {
  const low = [Z, Y, X], high = [0, 0, 0];
  for (let k = 0, p = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++, p++) if (data[p]) [k, j, i].forEach((v, a) => { low[a] = Math.min(low[a], v - 1); high[a] = Math.max(high[a], v + 1); });
  return [low, high];
}

// Panoramic outlines: where the curved slice along the arch cuts each tooth, as on the flat slices.
export async function panoramicOutlines(anatomy, frame, depth, canalSlab, breathe, step = 2) {
  const columns = Math.floor((frame.count - 1) / step) + 1, rows = Math.floor((depth - 1) / step) + 1, { ratio, shape: [Z, Y, X] } = anatomy.grid;
  const pick = new Map(), canal = new Float32Array(columns * rows), canalAt = fieldSampler({ data: anatomy.canal, shape: anatomy.grid.shape });
  const teeth = anatomy.teeth.map((tooth) => ({ tooth, at: (tooth.sampler ||= fieldSampler(tooth.field)), low: tooth.field.origin, high: tooth.field.origin.map((o, a) => o + tooth.field.shape[a]) }));
  for (let c = 0; c < columns; c++) {
    if (c % 16 === 0) await breathe?.();
    const i = c * step, [px, py] = frame.points[i], [nx, ny] = frame.normals[i];
    const x = px / ratio[2], y = py / ratio[1];
    for (const t of teeth) {
      if (x < t.low[2] - 1 || x > t.high[2] || y < t.low[1] - 1 || y > t.high[1]) continue;
      let field = pick.get(t.tooth.id); if (!field) pick.set(t.tooth.id, field = new Float32Array(columns * rows));
      for (let r = 0; r < rows; r++) { const z = (depth - 1 - r * step) / ratio[0]; if (z >= t.low[0] - 1 && z <= t.high[0]) field[r * columns + c] = t.at(z, y, x); }
    }
    // The canal runs cheek to tongue relative to the arch, so it is projected from a deeper slab.
    if (anatomy.hasCanal) for (let o = -canalSlab; o <= canalSlab; o += 3) {
      const x = (px + nx * o) / ratio[2], y = (py + ny * o) / ratio[1];
      if (x < 0 || y < 0 || x > X - 1 || y > Y - 1) continue;
      for (let r = 0; r < rows; r++) { const z = (depth - 1 - r * step) / ratio[0]; if (z > Z) continue; const v = canalAt(z, y, x), p = r * columns + c; if (v > canal[p]) canal[p] = v; }
    }
  }
  const result = { teeth: [], canal: anatomy.hasCanal ? outline(canal, columns, rows, EDGE, 0.5, 0.5, step) : null, rows: null, at: null };
  let low = depth, high = 0;
  // A tooth that stands beside the arch isn't cut, but keeps its number.
  const beside = ({ center: [, y, x] }) => frame.points.reduce((best, [a, b], i) => { const d = Math.hypot(a - x, b - y); return d < best[0] ? [d, i] : best; }, [Infinity, 0])[1];
  for (const { tooth } of teeth) {
    const field = pick.get(tooth.id), path = field && outline(field, columns, rows, EDGE, 0.5, 0.5, step);
    if (!path) { result.teeth.push({ tooth, path, column: beside(tooth) }); continue; }
    let sum = 0, count = 0, top = rows, bottom = 0;
    for (let r = 0; r < rows; r++) for (let c = 0; c < columns; c++) if (field[r * columns + c] >= EDGE) { sum += c; count++; top = Math.min(top, r); bottom = Math.max(bottom, r); }
    low = Math.min(low, top * step); high = Math.max(high, bottom * step);
    result.teeth.push({ tooth, path, field, column: sum / count * step, top: top * step, bottom: bottom * step });
  }
  if (high > low) result.rows = [low, high];
  result.at = (u, v) => { const p = Math.round(v / step) * columns + Math.round(u / step); let best = null, value = EDGE; for (const t of result.teeth) if (t.field?.[p] > value) { value = t.field[p]; best = t.tooth; } return best; };
  return result;
}

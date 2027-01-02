// Which tooth is which on a panoramic. The network that looks for findings gives the numbers too: it first sees
// the whole jaw at a third of the size, because a tooth's number depends on its neighbours and its side.
// No DOM, so it runs in Node tests. Trained by tools/xray/number.py.
import { universal } from "../autoseg.mjs?v=20270101d";
import { preshrink } from "./image.mjs?v=20270101d";

export const VIEW = { width: 768, height: 512 }; // two looks of 512 x 512 that share their middle third
const SCALE = VIEW.width / (0.696 * 3480); // its pixels per pixel at the tile model's scale
// The network's classes: 1 to 8 are FDI 11 to 18, then 21 to 28, 31 to 38 and 41 to 48.
const fdi = (c) => (((c - 1) >> 3) + 1) * 10 + ((c - 1) & 7) + 1, upper = (c) => c <= 16;
// A tooth's place along its jaw, 0 to 15 from the picture's left, and back.
const place = (c) => { const n = fdi(c) % 10; return [1, 4].includes(Math.floor(fdi(c) / 10)) ? 8 - n : 7 + n; };
const toothAt = (k, top) => universal(((k < 8) ? (top ? 1 : 4) : (top ? 2 : 3)) * 10 + (k < 8 ? 8 - k : k - 7));

// The looks as the network wants them, and how to get from the picture to the view they make up.
export function overview({ image, width, height, factor, area: [x0, y0, x1, y1] }, { mean, std }) {
  const scale = factor * SCALE, small = preshrink(image, width, height, scale), cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, side = VIEW.height;
  const at = (x, y) => x < 0 || y < 0 || x >= small.width || y >= small.height ? 0 : small.image[y * small.width + x];
  const looks = [0, VIEW.width - side].map((left) => {
    const tile = new Float32Array(side * side);
    for (let v = 0, p = 0; v < side; v++) for (let u = left; u < left + side; u++, p++) {
      const x = ((u - VIEW.width / 2) / scale + cx + 0.5) / small.scale - 0.5, y = ((v - VIEW.height / 2) / scale + cy + 0.5) / small.scale - 0.5, i = Math.floor(x), j = Math.floor(y), a = x - i, b = y - j;
      tile[p] = (((at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b) / 255 - mean) / std;
    }
    return tile;
  });
  return { looks, toView: (x, y) => [(x - cx) * scale + VIEW.width / 2, (y - cy) * scale + VIEW.height / 2], toPicture: (u, v) => [(u - VIEW.width / 2) / scale + cx, (v - VIEW.height / 2) / scale + cy] };
}

// The class at every place of the view, or 0 where there is no tooth or the network isn't sure. looks: for both,
// the chance of every class at a quarter of the resolution.
export function together([a, b], classes = 33, least = 0.5) {
  const side = VIEW.height / 4, W = VIEW.width / 4, shift = W - side, chance = new Float32Array(classes * side * W), top = new Uint8Array(side * W), best = new Uint8Array(VIEW.width * VIEW.height);
  for (let c = 0; c < classes; c++) for (let y = 0; y < side; y++) for (let x = 0; x < W; x++) {
    const right = Math.max(0, Math.min(1, (x - shift + 0.5) / (side - shift))), q = (c * side + y) * side; // from one look to the other across what they share
    chance[(c * side + y) * W + x] = (right < 1 ? a[q + x] * (1 - right) : 0) + (right > 0 ? b[q + x - shift] * right : 0);
  }
  for (let p = 0; p < side * W; p++) { let most = -1; for (let c = 0; c < classes; c++) { const v = chance[c * side * W + p]; if (v > most) { most = v; top[p] = c; } } }
  for (let v = 0, p = 0; v < VIEW.height; v++) for (let u = 0; u < VIEW.width; u++, p++) {
    const x = Math.max(0, Math.min(W - 1, (u + 0.5) / 4 - 0.5)), y = Math.max(0, Math.min(side - 1, (v + 0.5) / 4 - 0.5)), i = Math.min(W - 2, Math.floor(x)), j = Math.min(side - 2, Math.floor(y)), s = x - i, r = y - j;
    const near = [j * W + i, j * W + i + 1, (j + 1) * W + i, (j + 1) * W + i + 1], share = [(1 - s) * (1 - r), s * (1 - r), (1 - s) * r, s * r]; let most = least;
    for (const q of near) { const c = top[q]; if (!c || c === best[p]) continue; const o = c * side * W, value = near.reduce((sum, n, k) => sum + chance[o + n] * share[k], 0); if (value > most) { most = value; best[p] = c; } }
  }
  return best;
}

// best: the class at every place of the view. Keeps the largest piece of every number. Returns
// {map, teeth: Map(class -> {x, y, size, end})} in the view's pixels; end: where its roots end.
export function findTeeth(best, { width: w, height: h } = VIEW, least = 120) {
  const seen = new Uint8Array(w * h), kept = new Map();
  for (let start = 0; start < w * h; start++) {
    const c = best[start]; if (!c || seen[start]) continue;
    const piece = [start]; seen[start] = 1;
    for (const p of piece) { const x = p % w; for (const q of [x ? p - 1 : p, x < w - 1 ? p + 1 : p, p - w, p + w]) if (q >= 0 && q < w * h && !seen[q] && best[q] === c) { seen[q] = 1; piece.push(q); } }
    if (piece.length >= least && piece.length > (kept.get(c)?.length || 0)) kept.set(c, piece);
  }
  const map = new Uint8Array(w * h), teeth = new Map();
  for (const [c, piece] of [...kept].sort((a, b) => a[0] - b[0])) {
    const mean = (list) => [list.reduce((s, p) => s + p % w, 0) / list.length, list.reduce((s, p) => s + Math.floor(p / w), 0) / list.length];
    for (const p of piece) map[p] = c;
    const sorted = piece.sort((a, b) => a - b), few = Math.max(1, Math.round(piece.length * 0.06)), [x, y] = mean(piece); teeth.set(c, { x, y, size: piece.length, end: mean(upper(c) ? sorted.slice(0, few) : sorted.slice(-few)) });
  }
  return { map, teeth };
}

// The numbers (Universal, 1 to 32) of whatever covers these places of the view. Usually one; a bridge has more.
// Where no tooth was seen, such as at an implant, the gap between its neighbours decides.
export function numbersAt(points, { map, teeth }, { beside = false, several = false } = {}, { width: w, height: h } = VIEW) {
  if (!teeth.size || !points.length) return [];
  const votes = new Map(), vote = (u, v) => { const c = u >= 0 && v >= 0 && u < w && v < h ? map[v * w + u] : 0; if (c) votes.set(c, (votes.get(c) || 0) + 1); return c; };
  let hit = 0; for (const [u, v] of points) if (vote(Math.round(u), Math.round(v))) hit++;
  const most = () => [...votes].sort((a, b) => b[1] - a[1]), x = points.reduce((s, p) => s + p[0], 0) / points.length, y = points.reduce((s, p) => s + p[1], 0) / points.length;
  if (hit >= points.length * 0.35) return (several ? most().filter(([, n]) => n >= points.length * 0.12) : most().slice(0, 1)).map(([c]) => universal(fdi(c))).sort((a, b) => a - b);
  if (beside) { // a dark area lies around a root tip, mostly beside the tooth itself
    for (const r of [3, 6, 10, 16]) { for (const [u, v] of points) for (let a = 0; a < 8; a++) vote(Math.round(u + r * Math.cos(a * Math.PI / 4)), Math.round(v + r * Math.sin(a * Math.PI / 4))); if (votes.size) return [universal(fdi(most()[0][0]))]; }
    return [];
  }
  const [near] = [...teeth].sort((a, b) => Math.hypot(a[1].x - x, a[1].y - y) - Math.hypot(b[1].x - x, b[1].y - y))[0], top = upper(near), row = [...teeth].filter(([c]) => upper(c) === top).map(([c, t]) => [t.x, place(c)]).sort((a, b) => a[0] - b[0]);
  const left = row.filter((t) => t[0] <= x).at(-1), right = row.find((t) => t[0] > x); let k;
  if (left && right) { if (right[1] - left[1] < 2) return most().slice(0, 1).map(([c]) => universal(fdi(c))); k = Math.max(left[1] + 1, Math.min(right[1] - 1, Math.round(left[1] + (right[1] - left[1]) * (x - left[0]) / Math.max(1, right[0] - left[0])))); } else k = left ? left[1] + 1 : right[1] - 1;
  return k < 0 || k > 15 ? [] : [toothAt(k, top)];
}

// A dark area at a root tip needs a root: a numbered tooth, or a leftover root or root canal filling close by.
// Without one it is the nose, the sinus or the jaw joint. reach: 3.5 mm, in pixels at the tile model's scale.
export function withRoots(found, factor, reach = 50) {
  const roots = found.filter((m) => m.kind === "stump" || m.kind === "root_filling").map((m) => m.box), near = ([a, b, c, d], [e, f, g, h]) => Math.max(a - g, e - c, b - h, f - d) < reach / factor;
  return found.filter((m) => m.kind !== "lesion" || m.teeth.length || roots.some((box) => near(m.box, box)));
}

// Tooth numbers in few characters: 4, 5 or 13–15 or 13, 15.
export const spell = (ids) => ids.length > 2 && ids.at(-1) - ids[0] === ids.length - 1 ? `${ids[0]}–${ids.at(-1)}` : ids.join(", ");

// What the page shows of the teeth themselves, in the picture's pixels.
export const listTeeth = ({ teeth }, { toPicture }) => [...teeth].map(([c, t]) => ({ id: universal(fdi(c)), at: toPicture(t.x, t.y), end: toPicture(...t.end) })).sort((a, b) => a.id - b.id);

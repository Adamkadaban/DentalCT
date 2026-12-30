// Pure geometry helpers shared by the viewer and Node tests. Arrays are z,y,x.

// Slice pixel -> linked voxel indices; matches sampler.slice row/column conventions.
export function pointToIndices(plane, [u, v], shape, origin) {
  const c = Math.floor(u), r = Math.floor(v);
  if (plane === "axial") return { sagittal: origin[2] + c, coronal: origin[1] + r };
  if (plane === "coronal") return { sagittal: origin[2] + c, axial: origin[0] + shape[0] - 1 - r };
  return { coronal: origin[1] + c, axial: origin[0] + shape[0] - 1 - r };
}

// Evenly resampled arch (x,y voxel coordinates) with unit tangents and in-plane normals.
export function archFrame(arch, count) {
  const lengths = [0];
  for (let i = 1; i < arch.length; i++) lengths.push(lengths[i - 1] + Math.hypot(arch[i][0] - arch[i - 1][0], arch[i][1] - arch[i - 1][1]));
  const total = lengths[lengths.length - 1], points = [];
  for (let i = 0; i < count; i++) {
    const target = total * i / (count - 1);
    let j = 1;
    while (j < lengths.length - 1 && lengths[j] < target) j++;
    const f = (target - lengths[j - 1]) / ((lengths[j] - lengths[j - 1]) || 1);
    points.push([arch[j - 1][0] + f * (arch[j][0] - arch[j - 1][0]), arch[j - 1][1] + f * (arch[j][1] - arch[j - 1][1])]);
  }
  const tangents = [], normals = [];
  for (let i = 0; i < count; i++) {
    const a = points[Math.max(i - 1, 0)], b = points[Math.min(i + 1, count - 1)];
    const dx = b[0] - a[0], dy = b[1] - a[1], length = Math.hypot(dx, dy) || 1;
    tangents.push([dx / length, dy / length]); normals.push([-dy / length, dx / length]);
  }
  return { points, tangents, normals, count, length: total };
}

// Where an exported 3D polyline pierces the cross-section plane at arch index i.
export function planeCrossings(polyline, frame, index, half) {
  const [cx, cy] = frame.points[index], [tx, ty] = frame.tangents[index], [nx, ny] = frame.normals[index], out = [];
  for (let j = 0; j + 1 < polyline.length; j++) {
    const a = polyline[j], b = polyline[j + 1];
    const da = (a[0] - cx) * tx + (a[1] - cy) * ty, db = (b[0] - cx) * tx + (b[1] - cy) * ty;
    if (da === db || da * db > 0) continue;
    const f = da / (da - db), px = a[0] + f * (b[0] - a[0]), py = a[1] + f * (b[1] - a[1]), pz = a[2] + f * (b[2] - a[2]);
    const offset = (px - cx) * nx + (py - cy) * ny;
    if (Math.abs(offset) < half) out.push({ offset, z: pz });
  }
  return out;
}

// Panoramic polyline (arch index, z) for an exported 3D polyline; breaks where it leaves the slab.
export function panoramicTrace(polyline, frame, maxOffset, step = 1) {
  const runs = [];
  let run = [];
  for (let j = 0; j + 1 < polyline.length; j++) {
    const a = polyline[j], b = polyline[j + 1];
    const parts = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) / step));
    for (let s = 0; s <= parts; s++) {
      if (s === parts && j + 2 < polyline.length) continue;
      const f = s / parts, p = [a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])];
      let best = 0, distance = Infinity;
      for (let i = 0; i < frame.count; i++) {
        const d = (p[0] - frame.points[i][0]) ** 2 + (p[1] - frame.points[i][1]) ** 2;
        if (d < distance) { distance = d; best = i; }
      }
      const offset = (p[0] - frame.points[best][0]) * frame.normals[best][0] + (p[1] - frame.points[best][1]) * frame.normals[best][1];
      const inside = Math.abs(offset) <= maxOffset && best > 0 && best < frame.count - 1;
      if (inside) run.push([best, p[2]]);
      else if (run.length) { runs.push(run); run = []; }
    }
  }
  if (run.length) runs.push(run);
  return runs.filter((r) => r.length > 1);
}

// Dental arch (x, y) from found teeth, right to left, for scans without a traced one. Upper and
// lower teeth at the same position are averaged, then the curve is smoothed and extended past the
// last molars. Null when too few teeth span both sides.
export function archFromTeeth(teeth) {
  const places = new Map();
  for (const { universal, center } of teeth) {
    const place = universal <= 16 ? universal : 33 - universal, sum = places.get(place) || [0, 0, 0];
    places.set(place, [sum[0] + center[2], sum[1] + center[1], sum[2] + 1]);
  }
  const order = [...places.keys()].sort((a, b) => a - b);
  if (order.length < 6 || order[0] > 5 || order.at(-1) < 12) return null;
  let points = order.map((k) => { const [x, y, n] = places.get(k); return [x / n, y / n]; });
  for (let pass = 0; pass < 2; pass++) points = points.map((p, i) => i && i < points.length - 1 ? [0, 1].map((a) => (points[i - 1][a] + 2 * p[a] + points[i + 1][a]) / 4) : p);
  const beyond = (end, inner) => [0, 1].map((a) => end[a] + (end[a] - inner[a]) * 0.8);
  points = [beyond(points[0], points[1]), ...points, beyond(points.at(-1), points.at(-2))];
  // Catmull-Rom between the points, so cross-section angles turn smoothly.
  const curve = [];
  for (let i = 0; i + 1 < points.length; i++) {
    const [a, b, c, d] = [points[Math.max(0, i - 1)], points[i], points[i + 1], points[Math.min(points.length - 1, i + 2)]];
    for (let s = 0; s < 8; s++) { const t = s / 8; curve.push([0, 1].map((k) => 0.5 * (2 * b[k] + (c[k] - a[k]) * t + (2 * a[k] - 5 * b[k] + 4 * c[k] - d[k]) * t * t + (3 * b[k] - a[k] - 3 * c[k] + d[k]) * t ** 3))); }
  }
  return [...curve, points.at(-1)];
}

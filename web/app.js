import { makeSampler } from "./sampler.js?v=20270101d";
import { parseOverlays } from "./overlays.js?v=20270101d";
import { scanFingerprint } from "./fingerprint.mjs?v=20270101d";
import { MODELS, modelGrid, resampleForModel, unflipYX, pulpRegion, tileStarts } from "./autoseg.mjs?v=20270101d";
import { buildAnatomy, pulpProbability } from "./anatomy.mjs?v=20270101d";
import { encodeResults, decodeResults, looksLikeResults } from "./results-file.mjs?v=20270101d";
import { pointToIndices, archFrame, planeCrossings, panoramicTrace, archFromTeeth } from "./slice-math.mjs?v=20270101d";
import { View2D } from "./view2d.mjs?v=20270101d";
import { planeSection, obliqueSection, sectionOutlines, panoramicOutlines } from "./sections.mjs?v=20270101d";
import { drawChart } from "./chart.mjs?v=20270101d";
import { toothLength, canalGap, cheekSide } from "./measure.mjs?v=20270101d";

const $ = (selector) => document.querySelector(selector), $$ = (selector) => [...document.querySelectorAll(selector)];
const PLANES = ["axial", "coronal", "sagittal"], AXIS = { axial: 0, coronal: 1, sagittal: 2 };
const COLORS = { axial: "#e9cf5b", coronal: "#c39bff", sagittal: "#4fd0d9", accent: "#74b8ff", tooth: "rgba(233,237,240,.62)", pulp: "#ff7d8d", canal: "#5fd98a", tracing: "#ff9d45" };
const CUTS = 7, CROSS_HALF_MM = 15;
const S = {
  volume: null, meta: null, sampler: null, traced: { arch: [], canals: [] }, scanName: "",
  anatomy: null, selected: 0, hovered: 0, look: "bone", facts: new Map(),
  index: { axial: 0, coronal: 0, sagittal: 0 }, wc: 1048, ww: 4096, tab: "review", ruler: false, arch: 0.5, pano: null,
  view: null, busy: false, generation: 0, gpu: undefined,
  finder: null, job: 0, result: null, resultNote: "", pendingResults: null, example: "",
};
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));
// Falls back to 0.15 for layout only; nothing is shown in mm unless the scan states its voxel size.
const mm = (axis) => S.meta?.spacing_mm?.[axis] || 0.15, sized = () => !!S.meta?.spacing_mm;
const minutes = (seconds) => seconds < 50 ? "under a minute" : seconds < 90 ? "about a minute" : `about ${Math.round(seconds / 60)} min`;

function status(message = "", error = false) { const e = $("#status"); e.textContent = message; e.title = message; e.classList.toggle("error", error); }
function sceneMessage(message = "", error = false) { const e = $("#scene-message"); e.textContent = message; e.classList.toggle("error", error); }

// ---------- drawing ----------
let queued = false;
function redraw() {
  if (queued) return;
  queued = true;
  requestAnimationFrame(() => {
    queued = false;
    if (!S.volume) return;
    if (S.tab === "review") PLANES.forEach(drawSlice);
    if (S.tab === "panoramic") drawPanoramic();
    if (S.tab === "oblique") drawOblique();
  });
}
// Image canvases and outlines are kept until something they depend on changes.
const cache = new Map();
function cached(key, stamp, make) {
  const hit = cache.get(key);
  if (hit?.stamp === stamp) return hit.value;
  const value = make(); cache.set(key, { stamp, value }); return value;
}
function toCanvas(image) { const c = new OffscreenCanvas(image.width, image.height); c.getContext("2d").putImageData(image, 0, 0); return c; }
const show = { teeth: () => $("#show-outlines").checked, pulp: () => $("#show-pulp").checked && !!S.anatomy?.pulp, canal: () => $("#show-canal").checked, tracing: () => $("#show-tracing").checked };

function drawOutlines(context, view, lines) {
  view.inImageSpace(context, (px) => {
    context.lineJoin = "round";
    const stroke = (path, color, width) => { context.strokeStyle = color; context.lineWidth = width * px; context.stroke(path); };
    if (show.canal() && lines.canal) { context.fillStyle = "rgba(95,217,138,.2)"; context.fill(lines.canal); stroke(lines.canal, COLORS.canal, 1.5); }
    if (show.teeth()) for (const { tooth, path } of lines.teeth) {
      if (!path) continue;
      const on = tooth.id === S.selected, over = tooth.id === S.hovered;
      if (on) { context.fillStyle = "rgba(116,184,255,.10)"; context.fill(path); }
      stroke(path, on ? COLORS.accent : over ? "#fff" : COLORS.tooth, on ? 2 : over ? 1.75 : 1);
    }
    if (show.pulp()) for (const { tooth, path } of lines.pulp) if (!S.selected || tooth.id === S.selected) stroke(path, COLORS.pulp, 1.5);
  });
}
const views = {};
function drawSlice(plane) {
  const view = views[plane], index = S.index[plane], axis = AXIS[plane], [z] = S.meta.shape;
  view.setImage(cached(plane, `${S.generation}|${index}|${S.wc}|${S.ww}`, () => toCanvas(S.sampler.slice(plane, index, S.wc, S.ww))));
  const slider = view.slider; slider.max = S.meta.shape[axis] - 1; slider.value = index;
  slider.setAttribute("aria-valuetext", `Slice ${index + 1} of ${S.meta.shape[axis]}`);
  view.label.textContent = `${index + 1} / ${S.meta.shape[axis]}`;
  view.lines = S.anatomy ? cached(`${plane}-lines`, `${S.generation}|${index}|${S.anatomy.stamp}`, () => sectionOutlines(S.anatomy, planeSection(plane, index, S.meta.shape), view.image.width, view.image.height)) : null;
  view.cross = plane === "axial" ? [S.index.sagittal, S.index.coronal] : [plane === "coronal" ? S.index.sagittal : S.index.coronal, z - 1 - S.index.axial];
  view.draw();
}
const CROSS_COLORS = { axial: ["sagittal", "coronal"], coronal: ["sagittal", "axial"], sagittal: ["coronal", "axial"] };
const EDGES = { axial: ["R", "L", "A", "P"], coronal: ["R", "L", "S", "I"], sagittal: ["A", "P", "S", "I"] };
function sliceOverlay(plane) {
  return (context, view) => {
    const [w, h] = view.size, [x, y] = view.toScreen(view.cross[0] + 0.5, view.cross[1] + 0.5), gap = 14;
    if (view.lines) drawOutlines(context, view, view.lines);
    context.lineWidth = 1; context.globalAlpha = 0.75;
    for (const [color, ends] of [[COLORS[CROSS_COLORS[plane][0]], [[x, 0, x, y - gap], [x, y + gap, x, h]]], [COLORS[CROSS_COLORS[plane][1]], [[0, y, x - gap, y], [x + gap, y, w, y]]]]) {
      context.strokeStyle = color; context.beginPath();
      for (const [a, b, c, d] of ends) { context.moveTo(Math.round(a) + 0.5, Math.round(b) + 0.5); context.lineTo(Math.round(c) + 0.5, Math.round(d) + 0.5); }
      context.stroke();
    }
    context.globalAlpha = 1;
    const [left, right, top, bottom] = EDGES[plane], big = h > 420, font = `600 ${big ? 13 : 11}px system-ui, sans-serif`;
    view.text(context, left, 12, h / 2, { font }); view.text(context, right, w - 34, h / 2, { font, align: "right" });
    view.text(context, top, w / 2, 16, { font, align: "center" }); view.text(context, bottom, w / 2, h - 14, { font, align: "center" });
    if (sized()) view.scaleBar(context);
  };
}
function makeSliceViews() {
  for (const plane of PLANES) {
    const pane = $(`.pane[data-plane=${plane}]`), canvas = document.createElement("canvas"), name = document.createElement("span"), label = document.createElement("span"), reset = document.createElement("button"), slider = document.createElement("input"), enlarge = document.createElement("button");
    canvas.tabIndex = 0; canvas.setAttribute("aria-label", `${plane} slice. Click to link the other slices; scroll or arrow keys change slice.`);
    name.className = "name"; name.textContent = plane[0].toUpperCase() + plane.slice(1); label.className = "slice-value";
    slider.type = "range"; slider.min = 0; slider.className = "sl"; slider.setAttribute("aria-label", `${plane} slice`);
    enlarge.className = "enlarge"; enlarge.setAttribute("aria-label", `Show ${plane} large`); enlarge.title = "Show large";
    reset.className = "reset"; reset.textContent = "Reset zoom"; reset.hidden = true;
    pane.append(canvas, name, label, slider, enlarge, reset);
    const step = (delta) => { if (!S.volume) return; S.index[plane] = Math.max(0, Math.min(S.meta.shape[AXIS[plane]] - 1, S.index[plane] + delta)); redraw(); };
    const view = views[plane] = new View2D(canvas, {
      mm: () => plane === "axial" ? [mm(2), mm(1)] : plane === "coronal" ? [mm(2), mm(0)] : [mm(1), mm(0)],
      contextKey: () => `${plane}|${S.index[plane]}`, tool: () => S.ruler ? "ruler" : "", measured: updateUI, step: (n) => step(-n), level, overlay: sliceOverlay(plane),
      point(u, v) { Object.assign(S.index, pointToIndices(plane, [u, v], S.meta.shape, [0, 0, 0])); redraw(); },
      double() { const id = S.anatomy?.toothAt(S.index.axial, S.index.coronal, S.index.sagittal); if (id) selectTooth(id, { moveSlices: false }); },
      drawn: (v) => { reset.hidden = v.zoom <= 1.01; },
      hover(p) {
        if (!S.anatomy) return;
        const at = p && { ...S.index, ...pointToIndices(plane, p, S.meta.shape, [0, 0, 0]) }; hover(at ? S.anatomy.toothAt(at.axial, at.coronal, at.sagittal) : 0);
      },
    });
    Object.assign(view, { slider, label });
    reset.onclick = () => { view.fit(); view.draw(); };
    slider.oninput = () => { S.index[plane] = +slider.value; redraw(); };
    canvas.addEventListener("keydown", (event) => {
      const delta = { ArrowUp: 1, ArrowRight: 1, ArrowDown: -1, ArrowLeft: -1, PageUp: 10, PageDown: -10 }[event.key];
      if (delta) { event.preventDefault(); step(delta); }
    });
  }
  for (const button of $$(".enlarge")) button.onclick = () => showMain(button.closest(".pane").dataset.plane);
}
function showMain(plane) {
  const review = $("#review"); review.dataset.main = plane; review.classList.remove("grid");
  if (S.selected) frameSlices(); updateUI(); redraw();
}
function level(dx, dy) { setWindow(S.wc + dy * 4, S.ww + dx * 8); }
function setWindow(wc, ww) {
  S.wc = Math.round(Math.max(-1000, Math.min(4000, wc))); S.ww = Math.round(Math.max(1, Math.min(6000, ww)));
  $("#wc").value = $("#wc-value").value = S.wc; $("#ww").value = $("#ww-value").value = S.ww; redraw();
}
// Zooms the slices to the selected tooth with some context around it.
function frameSlices() {
  const tooth = S.anatomy?.tooth(S.selected);
  requestAnimationFrame(() => {
    for (const plane of PLANES) {
      const view = views[plane];
      if (!view.image) continue;
      if (!tooth || !$("#follow").checked) { view.fit(); view.draw(); continue; }
      const { origin_zyx: [oz, oy, ox], shape: [sz, sy, sx] } = tooth.crop, z = S.meta.shape[0], pad = 60;
      view.frame(plane === "axial" ? [ox - pad, oy - pad, ox + sx + pad, oy + sy + pad] : plane === "coronal" ? [ox - pad, z - oz - sz - pad, ox + sx + pad, z - oz + pad] : [oy - pad, z - oz - sz - pad, oy + sy + pad, z - oz + pad]);
      view.draw();
    }
  });
}

// ---------- panoramic and cross-sections ----------
const cuts = [];
let panoView = null;
function makePanoViews() {
  const move = (u) => { S.arch = Math.max(0, Math.min(1, u / (S.pano.frame.count - 1))); redraw(); };
  panoView = new View2D($("#pc"), {
    mm: () => [mm(2), mm(0)], contextKey: () => `pano|${$("#slab").value}`, level, overlay: panoOverlay,
    step: (n) => move(S.arch * (S.pano.frame.count - 1) + n * 1 / mm(2)),
    point(u, v, event, phase) { move(u); if (phase === "click") { const tooth = S.pano.lines?.at(u, v); if (tooth && tooth.id !== S.selected) selectTooth(tooth.id, { moveCut: false }); } },
    hover: (p) => hover(p ? S.pano?.lines?.at(...p)?.id || 0 : 0),
  });
  $("#pc").addEventListener("keydown", (event) => { const d = { ArrowLeft: -1, ArrowRight: 1 }[event.key]; if (d && S.pano) { event.preventDefault(); move(S.arch * (S.pano.frame.count - 1) + d / mm(2)); } });
  for (let n = 0; n < CUTS; n++) {
    const pane = document.createElement("section"), canvas = document.createElement("canvas"), offset = n - (CUTS - 1) / 2;
    pane.className = `pane cut${offset ? "" : " current"}`; pane.append(canvas); $("#strip").append(pane);
    canvas.setAttribute("aria-label", offset ? `Cross-section ${offset < 0 ? "before" : "after"} the current one` : "Current cross-section");
    const cut = { offset, column: 0, valid: false };
    cut.view = new View2D(canvas, {
      mm: () => [mm(2), mm(0)], contextKey: () => `cut|${cut.column.toFixed(1)}`, tool: () => S.ruler ? "ruler" : "", measured: updateUI, level,
      step: (d) => move(S.arch * (S.pano.frame.count - 1) + d / mm(2)), overlay: (context, view) => cutOverlay(context, view, cut),
      point(u, v, event, phase) { if (phase === "click" && offset && cut.valid) move(cut.column); },
    });
    cuts.push(cut);
  }
}
function panoState() {
  if (S.pano) return S.pano;
  const length = archFrame(S.traced.arch, 50).length, frame = archFrame(S.traced.arch, Math.max(200, Math.min(1400, Math.round(length)))), N = frame.count;
  const cx = frame.points.reduce((s, p) => s + p[0], 0) / N, cy = frame.points.reduce((s, p) => s + p[1], 0) / N;
  S.pano = {
    frame, lines: null, pending: false, rightFirst: frame.points[0][0] < S.meta.shape[2] / 2,
    buccal: frame.points.map((p, i) => (p[0] - cx) * frame.normals[i][0] + (p[1] - cy) * frame.normals[i][1] >= 0),
    traces: S.traced.canals.map((canal) => panoramicTrace(canal.points, frame, 100)),
  };
  return S.pano;
}
async function outlinePanoramic(pano) {
  if (pano.lines || pano.pending || !S.anatomy) return;
  pano.pending = true; const anatomy = S.anatomy;
  const lines = await panoramicOutlines(anatomy, pano.frame, S.meta.shape[0], Math.round(9 / mm(2)), tick);
  pano.pending = false;
  if (S.pano !== pano || S.anatomy !== anatomy) return;
  pano.lines = lines;
  if (S.selected) followCut();
  framePanoramic(); redraw();
}
// Crops the empty top and bottom of the panoramic once teeth are known.
function framePanoramic() {
  const lines = S.pano?.lines;
  if (!lines?.rows || !panoView.image) return;
  const [low, high] = lines.rows, pad = 13 / mm(0);
  panoView.frame([0, Math.max(0, low - pad), S.pano.frame.count, Math.min(S.meta.shape[0], high + pad)], 3);
}
function followCut() { const at = S.pano?.lines?.teeth.find((t) => t.tooth.id === S.selected); if (at) S.arch = at.column / (S.pano.frame.count - 1); }
function drawPanoramic() {
  const pano = panoState(), [z] = S.meta.shape, slab = Math.max(1, Math.round($("#slab").value / 2 / mm(2))), first = !panoView.image, N = pano.frame.count;
  const raw = cached("pano-raw", `${S.generation}|${slab}`, () => S.sampler.panoramicRaw(pano.frame, slab));
  panoView.setImage(cached("pano", `${S.generation}|${slab}|${S.wc}|${S.ww}`, () => toCanvas(S.sampler.window(raw, N, z, S.wc, S.ww))));
  outlinePanoramic(pano); if (first) framePanoramic();
  const spacing = +$("#spacing").value / mm(2), center = S.arch * (N - 1), W = Math.round(CROSS_HALF_MM / mm(2)) * 2;
  for (const cut of cuts) { cut.column = center + cut.offset * spacing; cut.valid = cut.column >= 0 && cut.column <= N - 1; }
  panoView.draw();
  for (const cut of cuts) {
    if (!cut.valid) { cut.view.setImage(null); cut.view.draw(); continue; }
    const i = cut.index = Math.round(cut.column), [px, py] = pano.frame.points[i], [nx, ny] = pano.frame.normals[i];
    // Every section is shown cheek side left, tongue side right.
    const flip = pano.buccal[i] ? -1 : 1; cut.flip = flip;
    cut.view.setImage(cached(`cut${cut.offset}`, `${S.generation}|${i}|${S.wc}|${S.ww}`, () => {
      const line = flip > 0 ? pano.frame : { ...pano.frame, normals: { [i]: [-nx, -ny] } };
      return toCanvas(S.sampler.window(S.sampler.crossRaw(line, i, W / 2), W, z, S.wc, S.ww));
    }));
    cut.lines = S.anatomy ? cached(`cut${cut.offset}-lines`, `${S.generation}|${i}|${S.anatomy.stamp}`, () => sectionOutlines(S.anatomy, { base: [z - 1, py - flip * ny * W / 2, px - flip * nx * W / 2], du: [0, flip * ny, flip * nx], dv: [-1, 0, 0] }, W, z)) : null;
    if (pano.lines?.rows) { const [low, high] = pano.lines.rows; cut.view.frame([0, Math.max(0, low - 50), W, Math.min(z, high + 90)], 4); }
    cut.view.draw();
  }
  const side = pano.frame.points[Math.round(center)][0] < S.meta.shape[2] / 2 ? "Patient's right" : "Patient's left";
  const near = pano.lines?.teeth.map((t) => ({ t, d: Math.abs(t.column - center) * mm(2) })).filter((e) => e.d < 4).sort((a, b) => a.d - b.d).slice(0, 2).map((e) => e.t.tooth.universal).sort((a, b) => a - b);
  $("#cross-detail").textContent = near?.length ? `${side}, near ${near.map((n) => `#${n}`).join(" and ")}` : side;
}
function panoOverlay(context, view) {
  const pano = S.pano, [w, h] = view.size, N = pano.frame.count, z = S.meta.shape[0];
  if (pano.lines) {
    drawOutlines(context, view, { teeth: pano.lines.teeth, pulp: [], canal: pano.lines.canal });
    const last = [-99, -99];
    for (const t of [...pano.lines.teeth].sort((a, b) => a.column - b.column)) {
      const lower = t.tooth.universal > 16 ? 1 : 0, [x] = view.toScreen(t.column, 0), y = lower ? h - 16 : 16, on = t.tooth.id === S.selected;
      if (x - last[lower] < 17 && !on) continue;
      last[lower] = x; view.text(context, `${t.tooth.universal}`, x, y, { align: "center", color: on ? COLORS.accent : "rgba(232,238,242,.8)", font: `600 ${on ? 14 : 12}px system-ui, sans-serif` });
    }
  }
  if (show.tracing() && pano.traces.length) view.inImageSpace(context, (px) => {
    context.strokeStyle = COLORS.tracing; context.lineWidth = 2 * px; context.setLineDash([7 * px, 5 * px]);
    for (const runs of pano.traces) for (const run of runs) { context.beginPath(); run.forEach(([i, k], n) => context[n ? "lineTo" : "moveTo"](i + 0.5, z - 1 - k)); context.stroke(); }
  });
  for (const cut of cuts) {
    if (!cut.valid) continue;
    const [x] = view.toScreen(cut.column + 0.5, 0), current = !cut.offset;
    context.strokeStyle = current ? COLORS.accent : "rgba(116,184,255,.4)"; context.lineWidth = current ? 2 : 1; context.beginPath(); context.moveTo(x, current ? 0 : h * 0.3); context.lineTo(x, current ? h : h * 0.7); context.stroke();
  }
  const font = "600 13px system-ui, sans-serif";
  view.text(context, pano.rightFirst ? "R" : "L", 12, h / 2, { font }); view.text(context, pano.rightFirst ? "L" : "R", w - 12, h / 2, { font, align: "right" });
  if (sized()) view.scaleBar(context, { bottom: 34 });
}
function cutOverlay(context, view, cut) {
  const [w, h] = view.size, z = S.meta.shape[0], half = view.image.width / 2;
  if (cut.lines) drawOutlines(context, view, cut.lines);
  if (show.tracing()) for (const canal of S.traced.canals) for (const hit of planeCrossings(canal.points, S.pano.frame, cut.index, half)) {
    const [x, y] = view.toScreen(half + cut.flip * hit.offset, z - 1 - hit.z), r = (canal.radius || 1.25) / mm(2) * view.scale[0];
    context.strokeStyle = COLORS.tracing; context.lineWidth = 2; context.beginPath(); context.arc(x, y, Math.max(3, r), 0, Math.PI * 2); context.stroke();
  }
  view.text(context, cut.offset ? `${cut.offset > 0 ? "+" : "−"}${Math.abs(cut.offset * $("#spacing").value)} mm` : "Current", 8, 13, { color: cut.offset ? "#b9c4ce" : COLORS.accent, font: "600 12px system-ui, sans-serif" });
  view.text(context, "Cheek", 8, h - 12); view.text(context, "Tongue", w - 8, h - 12, { align: "right" });
  if (!cut.offset && sized()) view.scaleBar(context, { bottom: 32, x: 9 });
}

// ---------- oblique ----------
let obliqueView = null;
// Cuts through the crosshair set in Review, which sits on the selected tooth.
function drawOblique() {
  const size = 420, turn = +$("#az").value, tilt = +$("#el").value, depth = +$("#od").value;
  const section = obliqueSection([S.index.axial, S.index.coronal, S.index.sagittal], turn, tilt, depth, size, S.meta.spacing_mm || [1, 1, 1]), stamp = `${S.generation}|${Object.values(S.index)}|${turn}|${tilt}|${depth}`;
  obliqueView.setImage(cached("oblique", `${stamp}|${S.wc}|${S.ww}`, () => toCanvas(S.sampler.plane(section, size, S.wc, S.ww))));
  obliqueView.lines = S.anatomy ? cached("oblique-lines", `${stamp}|${S.anatomy.stamp}`, () => sectionOutlines(S.anatomy, section, size, size)) : null;
  $("#az-value").value = `${turn}°`; $("#el-value").value = `${tilt}°`; $("#od-value").value = `${depth.toFixed(1)} mm`;
  const id = S.anatomy?.toothAt(S.index.axial, S.index.coronal, S.index.sagittal); $("#oblique-about").textContent = id ? `Through #${id}` : "Through the crosshair";
  obliqueView.section = section; obliqueView.draw();
}

// ---------- 3D ----------
// The scanner reconstructs a cylinder; columns outside it hold one constant value.
function fieldOfView(volume, [z, y, x]) {
  let fill = Infinity;
  for (let i = 0; i < volume.length; i += 997) if (volume[i] < fill) fill = volume[i];
  const levels = Array.from({ length: 12 }, (_, n) => Math.floor((n + 0.5) * z / 12) * y * x);
  let inside = 0, si = 0, sj = 0, total = 0;
  for (let j = 0; j < y; j += 2) for (let i = 0; i < x; i += 2) { total++; if (levels.some((base) => volume[base + j * x + i] > fill)) { inside++; si += i; sj += j; } }
  if (!inside || inside > total * 0.97) return null;
  return { center: [si / inside, sj / inside], radius: Math.sqrt(inside * 4 / Math.PI) };
}
// Checks GPU speed once: decides 3D detail and whether tooth finding can start by itself.
async function probeGpu() {
  if (S.gpu !== undefined) return S.gpu;
  if (!navigator.gpu || new URLSearchParams(location.search).get("gpu") === "off") return (S.gpu = null);
  const worker = new Worker("./segment-worker.js?v=20270101d", { type: "module" });
  S.gpu = await new Promise((resolve) => {
    const timer = setTimeout(() => resolve(null), 15000), done = (value) => { clearTimeout(timer); resolve(value); };
    worker.onmessage = ({ data }) => { if (data.phase === "probe") done(data.gpu); };
    worker.onerror = () => done(null);
    worker.postMessage({ probe: true });
  });
  worker.terminate();
  return S.gpu;
}
const FAST = 8e8; // multiply-adds per ms; dedicated GPUs are above this, integrated ones below
async function startView() {
  const job = S.viewJob = (S.viewJob || 0) + 1;
  S.view?.dispose(); S.view = null; sceneMessage("Preparing 3D…");
  await tick();
  const gpu = await probeGpu();
  if (job !== S.viewJob) return;
  let view = null;
  try {
    const { initVolume } = await import("./vol3d.js?v=20270101d");
    view = await initVolume($("#volume-canvas"), { volume: S.volume, shape: S.meta.shape, spacing: S.meta.spacing_mm || [0.15, 0.15, 0.15], fov: S.cutByScan, cancelled: () => job !== S.viewJob, detail: gpu?.rate > FAST ? "full" : "half" }, {
      onPick: (id) => { if (id > 0) selectTooth(id, { camera: false }); else if (id < 0 && S.selected) selectTooth(0); },
      onHover: (id) => hover(id, true), label: (id) => { const t = S.anatomy?.tooth(id); return t ? `#${t.universal} ${t.anatomy}` : ""; },
    });
  } catch (error) {
    if (job === S.viewJob) sceneMessage(`3D isn't available: ${error.message.split("\n")[0]}. The slices still work.`, true);
    return;
  }
  if (job !== S.viewJob) { view?.dispose(); return; }
  if (!view) { sceneMessage("This browser can't show 3D. The slices still work.", true); return; }
  S.view = view; sceneMessage(""); if (S.anatomy) view.setAnatomy(S.anatomy);
  if (S.selected) view.setSelection(S.selected, COLORS.accent);
  configureView(); view.setActive(S.tab === "review"); updateUI();
}
function configureView() {
  const isolate = !!S.selected && $("#isolate").checked && S.look !== "bone", pulp = S.look === "pulp", xray = S.look === "xray", teeth = S.look === "teeth" || pulp;
  S.view?.setMode(xray ? "mip" : "solid");
  S.view?.configure({
    allTeeth: S.anatomy && teeth && !isolate ? 1 : 0, sel: S.selected && (isolate || teeth) ? S.selected : 0, marked: S.selected,
    pulp: pulp ? 1 : 0, canal: show.canal() ? 1 : 0,
    canalSide: isolate ? (S.selected <= 8 || S.selected >= 25 ? -1 : 1) : 0, // the other side's canal would only clutter the background
    ctx: +$("#context").value / 100, shell: (pulp ? 0.35 : 1) * $("#shell").value / 100,
    hideUpper: $("#upper").getAttribute("aria-pressed") === "true" ? 0 : 1, hideLower: $("#lower").getAttribute("aria-pressed") === "true" ? 0 : 1,
  });
}
// Cheek-side direction (x, y) at a tooth: the traced arch's normal, else typical for that tooth.
function outward(tooth) {
  const [, cy, cx] = tooth.center;
  if (S.traced.arch.length > 1) {
    const frame = (S.archFrame ||= archFrame(S.traced.arch, 200)), mx = frame.points.reduce((s, p) => s + p[0], 0) / frame.count, my = frame.points.reduce((s, p) => s + p[1], 0) / frame.count;
    let best = 0, distance = Infinity;
    frame.points.forEach((p, i) => { const d = (p[0] - cx) ** 2 + (p[1] - cy) ** 2; if (d < distance) { distance = d; best = i; } });
    const [nx, ny] = frame.normals[best], [px, py] = frame.points[best], sign = (px - mx) * nx + (py - my) * ny >= 0 ? 1 : -1;
    return [nx * sign, ny * sign];
  }
  return cheekSide(tooth.universal);
}
function fitView() {
  const tooth = S.anatomy?.tooth(S.selected);
  if (tooth) S.view?.focus(tooth.center, tooth.crop.shape, outward(tooth)); else S.view?.fit();
}

// ---------- teeth ----------
let chart = null;
function hover(id, from3d = false) {
  if (id === S.hovered) return;
  S.hovered = id; chart?.hover(id); if (!from3d) S.view?.setHover(id); redraw();
}
function selectTooth(id, { camera = true, moveSlices = true, moveCut = true } = {}) {
  if (!S.anatomy || (id && !S.anatomy.tooth(id))) return;
  // Bone would hide a selected tooth, so selecting shows Teeth; clearing goes back.
  if (id && !S.selected && S.look === "bone") { S.look = "teeth"; S.lookBefore = "bone"; }
  if (!id && S.lookBefore) { S.look = S.lookBefore; S.lookBefore = null; }
  S.selected = id;
  const tooth = S.anatomy.tooth(id);
  if (tooth) $(tooth.universal <= 16 ? "#upper" : "#lower").setAttribute("aria-pressed", "true");
  S.view?.setSelection(id, COLORS.accent); configureView();
  if (tooth) {
    if (moveSlices) PLANES.forEach((plane, axis) => { S.index[plane] = tooth.center[axis]; });
    if (camera) fitView();
    if (moveCut) followCut();
  }
  chart?.select(id); frameSlices(); updateUI(); redraw();
}
function stepTooth(delta) {
  const teeth = S.anatomy?.teeth; if (!teeth?.length) return;
  const at = teeth.findIndex((t) => t.id === S.selected);
  selectTooth(teeth[at < 0 ? (delta > 0 ? 0 : teeth.length - 1) : (at + delta + teeth.length) % teeth.length].id);
}
function factsFor(tooth) {
  if (!S.facts.has(tooth.id)) {
    const spacing = MODELS.teeth.spacing, gap = !tooth.cut && tooth.universal > 16 && S.anatomy.hasCanal ? canalGap(tooth, S.anatomy, spacing) : null;
    S.facts.set(tooth.id, { length: tooth.cut ? null : toothLength(tooth, spacing)?.mm, gap, volume: tooth.volume_mm3 });
  }
  return S.facts.get(tooth.id);
}
function updateCard() {
  const tooth = S.anatomy?.tooth(S.selected), facts = $("#facts"), title = (text) => text[0].toUpperCase() + text.slice(1);
  $("#tooth-actions").hidden = !tooth; facts.replaceChildren(); $("#tooth-note").textContent = "";
  if (!tooth) { $("#tooth-name").textContent = S.anatomy ? `${S.anatomy.teeth.length} teeth found` : ""; $("#tooth-sub").textContent = "Pick one here or in 3D"; return; }
  $("#tooth-name").textContent = `#${tooth.universal} ${title(tooth.anatomy)}`; $("#tooth-sub").textContent = `FDI ${tooth.fdi}`;
  const add = (name, value) => { const dt = document.createElement("dt"), dd = document.createElement("dd"); dt.textContent = name; dd.textContent = value; facts.append(dt, dd); }, { length, gap, volume } = factsFor(tooth);
  if (length) add("Length", `about ${length.toFixed(0)} mm`);
  if (!tooth.cut) add("Volume", `about ${Math.round(volume / 10) * 10} mm³`);
  if (gap !== null) add("To nerve canal", gap < 0.75 ? "under 1 mm" : `about ${gap.toFixed(0)} mm`);
  $("#tooth-note").textContent = tooth.cut ? "Partly outside the scan, so not measured." : "Estimates, not for treatment.";
}
function setAnatomy(anatomy, { upgrade = false } = {}) {
  S.anatomy = anatomy; S.facts.clear();
  if (anatomy) anatomy.stamp = ++S.stamp || (S.stamp = 1);
  if (!upgrade) { S.selected = 0; S.hovered = 0; S.look = anatomy && S.example || "bone"; if (anatomy) S.example = ""; S.lookBefore = null; for (const id of ["#upper", "#lower"]) $(id).setAttribute("aria-pressed", "true"); }
  if (anatomy && S.traced.arch.length < 2) { const arch = archFromTeeth(anatomy.teeth); if (arch) { S.traced.arch = arch; S.pano = S.archFrame = null; } }
  if (S.pano) { S.pano.lines = null; S.pano.pending = false; }
  S.view?.setAnatomy(anatomy); S.view?.setSelection(S.selected, COLORS.accent); configureView();
  chart = anatomy ? drawChart($("#chart"), anatomy, { select: (id) => selectTooth(id === S.selected ? 0 : id), hover }) : null;
  $("#chart-key").textContent = anatomy?.teeth.length < 32 ? "Dashed: not found" : ""; if (!anatomy) $("#chart").replaceChildren(); else chart.select(S.selected);
  updateUI(); redraw();
}

// ---------- tooth finding ----------
const DATABASE = "dentalct-results", STORE = "segmentations", MODEL_CACHE = "dentalct-models-v1";
// Runs one request and always closes the connection, so "Clear saved data" is never blocked by it.
function database(mode, act) {
  return new Promise((resolve, reject) => {
    const open = indexedDB.open(DATABASE, 1);
    open.onupgradeneeded = () => open.result.createObjectStore(STORE);
    open.onerror = () => reject(open.error); open.onblocked = () => reject(new Error("storage is busy"));
    open.onsuccess = () => {
      const db = open.result; db.onversionchange = () => db.close();
      try {
        const transaction = db.transaction(STORE, mode), request = act(transaction.objectStore(STORE));
        transaction.oncomplete = () => { db.close(); resolve(request.result); }; transaction.onabort = transaction.onerror = () => { db.close(); reject(transaction.error); };
      } catch (error) { db.close(); reject(error); }
    };
  });
}
const loadResult = (key) => database("readonly", (store) => store.get(key)).catch(() => null);
const storeResult = (key, value) => database("readwrite", (store) => store.put(value, key)).catch(() => {}); // storage full or disabled
async function clearSaved() {
  await new Promise((resolve, reject) => { const r = indexedDB.deleteDatabase(DATABASE); r.onsuccess = resolve; r.onerror = () => reject(r.error); r.onblocked = () => reject(new Error("another DentalCT tab is using it")); });
  if (self.caches) await caches.delete(MODEL_CACHE);
}

const cpuThreads = () => self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 2)) : 1;
// In-browser CPU (WebAssembly) seconds per tile voxel x thread, measured on a 4-vCPU VM.
const CPU_COST = { teeth: 4.8e-5, pulp: 4.5e-5 };
const lowMemory = () => (navigator.deviceMemory || 8) <= 4;
const volumeOf = (tile) => tile.reduce((a, b) => a * b, 1);
const missing = () => S.result?.teeth ? S.result.pulp ? [] : ["pulp"] : ["teeth", "pulp"];
function estimateSeconds(backend) {
  return missing().reduce((sum, name) => {
    const model = MODELS[name], gpu = backend === "gpu", tile = gpu ? model.gpuTiles[0] : lowMemory() ? model.smallTile : model.cpuTile, step = gpu ? model.gpuStep : tile === model.cpuTile ? model.cpuStep : 0.5;
    // Pulp only covers the teeth's bounding box, typically about 55 x 80 x 80 percent of the scan.
    const size = modelGrid(model, S.meta.shape, S.meta.spacing_mm).map((g, a) => name === "pulp" ? Math.ceil(g.size * (a ? 0.8 : 0.55)) : g.size);
    const tiles = size.reduce((n, length, a) => n * tileStarts(Math.max(length, tile[a]), tile[a], step, model.trim, a === 1 ? "high" : null).length, 1);
    return sum + tiles * volumeOf(tile) * (gpu ? model.macs / S.gpu.rate / 1000 * (S.gpu.rate > FAST ? 1.1 : 1.6) : CPU_COST[name] / cpuThreads()) + 4;
  }, 0);
}
function setFinder(state) { S.finder = state; updateFinder(); }
function updateFinder() {
  const f = S.finder, box = $("#finder"), action = $("#finder-action"), other = $("#finder-other"), bar = $("#finder-progress"), text = $("#finder-text");
  box.hidden = !f || f.phase === "done"; if (box.hidden) return;
  const what = f.model === "pulp" ? "pulp" : "teeth", working = !["ask", "error", "cancelled"].includes(f.phase), stage = missing()[0] || "teeth";
  $("#finder-title").textContent = working ? `Finding ${what}` : f.phase === "error" ? `Couldn't find ${what}` : `Find ${stage}`;
  box.classList.toggle("error", f.phase === "error"); bar.hidden = $("#finder-cancel").hidden = !working; action.hidden = other.hidden = working; $("#finder-open").hidden = working || !!S.result?.teeth;
  if (!working && !sized()) { text.textContent = f.message; action.hidden = other.hidden = $("#finder-open").hidden = true; return; }
  if (!working) {
    const gpu = !!S.gpu && !f.gpuFailed, backend = gpu ? "gpu" : "cpu"; f.backend = backend;
    text.textContent = f.phase === "error" ? f.message : f.phase === "cancelled" ? "Stopped." : f.message || (gpu ? "Runs on this computer." : "Runs on this computer's CPU.");
    action.textContent = `${f.phase === "error" ? "Try again" : `Find ${stage}`} (${minutes(estimateSeconds(backend))})`;
    other.hidden = !gpu; if (gpu) other.textContent = `Use the CPU (${minutes(estimateSeconds("cpu"))})`;
    return;
  }
  bar.removeAttribute("value"); text.textContent = "Preparing…";
  if (f.phase === "assemble") text.textContent = "Almost done…";
  if (f.phase === "download") { text.textContent = `Downloading the model, ${Math.round(f.loaded / 1e6)} of ${Math.round(f.total / 1e6)} MB`; bar.value = f.loaded / f.total; }
  if (f.phase === "run") {
    const left = f.done ? (performance.now() - f.started) / f.done * (f.total - f.done) / 1000 : 0;
    text.textContent = left > 20 ? `${minutes(left)[0].toUpperCase()}${minutes(left).slice(1)} left` : "Almost done…"; bar.value = f.done / f.total;
  }
}
function stopFinding() { S.job++; S.worker?.terminate(); S.worker = null; S.cancel?.(); S.cancel = null; }

// Runs one model; resolves to packed predictions in scan orientation.
async function runModel(name, job, backend, region, small) {
  const model = MODELS[name], { volume, meta } = S, grid = modelGrid(model, meta.shape, meta.spacing_mm), shape = grid.map((g) => g.size);
  const input = await resampleForModel(volume, meta.shape, grid, model.flipYX, () => job !== S.job);
  const worker = S.worker = new Worker("./segment-worker.js?v=20270101d", { type: "module" }), gpu = backend === "gpu";
  try {
    return await new Promise((resolve, reject) => {
      let watchdog = 0;
      // A hung GPU can't be interrupted from inside; ending the worker releases it.
      const arm = (ms) => { clearTimeout(watchdog); if (gpu) watchdog = setTimeout(() => reject(Object.assign(new Error("the GPU stopped responding"), { gpu: true })), ms); };
      S.cancel = () => { clearTimeout(watchdog); reject(Object.assign(new Error("cancelled"), { cancelled: true })); };
      worker.onerror = (event) => { clearTimeout(watchdog); reject(new Error(event.message || "the tooth-finding worker failed")); };
      worker.onmessage = ({ data }) => {
        if (data.phase === "error") { clearTimeout(watchdog); reject(Object.assign(new Error(data.message), { gpu: data.gpu, memory: data.memory })); return; }
        if (data.phase === "done") { clearTimeout(watchdog); resolve(model.flipYX ? unflipYX(data.top, shape) : data.top); return; }
        if (data.phase === "run") arm(120000);
        if (data.phase !== "backend") setFinder({ ...data, model: name, started: data.phase === "run" && !data.done ? performance.now() : S.finder?.started });
      };
      const tiles = gpu ? model.gpuTiles : [small ? model.smallTile : model.cpuTile];
      worker.postMessage({ model: { ...model, fullTile: gpu ? model.gpuTiles[0] : model.cpuTile }, input, shape, backend, tiles, step: gpu ? model.gpuStep : model.cpuStep, region, gentle: gpu && !(S.gpu.rate > FAST) }, [input.buffer]);
    });
  } finally { worker.terminate(); if (S.worker === worker) { S.worker = null; S.cancel = null; } }
}
async function runStage(name, job, backend, region = null) {
  try { return await runModel(name, job, backend, region, lowMemory()); }
  catch (error) {
    if (!error.memory || backend !== "cpu" || lowMemory()) throw error;
    return runModel(name, job, backend, region, true); // smaller pieces, about half the memory
  }
}
// backend: "gpu" | "cpu" when the user chose, otherwise fast GPUs start by themselves.
async function findTeeth(backend = null) {
  stopFinding();
  const job = S.job, generation = S.generation, meta = S.meta, current = () => job === S.job && generation === S.generation, stop = () => !current();
  if (!meta.spacing_mm) { setFinder({ phase: "error", model: "teeth", message: "This scan has no voxel size, so nothing can be found or measured." }); return; }
  setFinder({ phase: "prepare", model: "teeth" });
  try {
    const fingerprint = await scanFingerprint(S.volume, meta), key = `v2|${fingerprint}|${MODELS.teeth.sha256}|${MODELS.pulp.sha256}`;
    const own = { teeth: MODELS.teeth.sha256, pulp: MODELS.pulp.sha256 };
    let { teeth = null, pulp = null, models = own } = (S.result?.fingerprint === fingerprint ? S.result : await loadResult(key)) || {};
    if (!current()) return;
    const file = S.pendingResults; S.pendingResults = null;
    if (file && (file.fingerprint !== fingerprint || !sameGrid(file, meta))) status("That results file is for a different scan.", true);
    else if (file) {
      const sameModels = file.header.models?.teeth === MODELS.teeth.sha256 && (!file.pulp || file.header.models?.pulp === MODELS.pulp.sha256);
      // A teeth-only file never replaces a more complete result, and only results from the
      // current models are kept for next time.
      if (file.pulp || !pulp) { teeth = file.teeth; pulp = file.pulp; models = { ...own, ...file.header.models }; if (sameModels && file.header.version > 1) await storeResult(key, { teeth, pulp }); }
      S.resultNote = `Loaded from a results file made ${new Date(file.header.created).toLocaleDateString()}${sameModels ? "" : " with different models"}.`;
    }
    S.result = teeth ? { fingerprint, teeth, pulp, models } : null;
    const assemble = async (model) => { setFinder({ phase: "assemble", model }); return buildAnatomy({ shape: meta.shape, spacing: meta.spacing_mm, teeth, pulp, stop, fov: S.cutByScan }); };
    const mayRun = (model) => {
      if (backend) return true;
      if (S.gpu?.rate > FAST) { backend = "gpu"; return true; }
      setFinder({ phase: "ask", model }); return false;
    };
    await probeGpu(); if (!current()) return;
    if (!teeth) {
      if (!mayRun("teeth")) return;
      teeth = await runStage("teeth", job, backend); if (!current()) return;
      models = own; S.result = { fingerprint, teeth, pulp, models }; await storeResult(key, { teeth, pulp });
    }
    const anatomy = await assemble(pulp ? "pulp" : "teeth"); if (!current()) return;
    // Tall scans open far from the teeth. Go to them, unless the user has already moved.
    if (!S.anatomy && anatomy.teeth.length && PLANES.every((p, i) => S.index[p] === Math.floor(meta.shape[i] / 2))) PLANES.forEach((p, i) => { S.index[p] = Math.round(anatomy.teeth.reduce((sum, t) => sum + t.center[i], 0) / anatomy.teeth.length); });
    setAnatomy(anatomy, { upgrade: !!S.anatomy });
    if (anatomy.warning) status(anatomy.warning, true); else if (!anatomy.teeth.length) status("No teeth were found in this scan.", true);
    const wanted = +new URLSearchParams(location.search).get("tooth"); if (wanted && !S.selected) selectTooth(wanted);
    if (pulp || !anatomy.teeth.length) { setFinder({ phase: "done" }); updateUI(); return; }
    if (!mayRun("pulp")) return;
    setFinder({ phase: "prepare", model: "pulp" });
    pulp = pulpProbability(await runStage("pulp", job, backend, pulpRegion(teeth, meta.shape, meta.spacing_mm))); if (!current()) return;
    models = { ...models, pulp: own.pulp }; S.result = { fingerprint, teeth, pulp, models };
    if (models.teeth === own.teeth) await storeResult(key, { teeth, pulp });
    const complete = await assemble("pulp"); if (!current()) return;
    setAnatomy(complete, { upgrade: true }); setFinder({ phase: "done" }); updateUI();
  } catch (error) {
    if (!current() || error.cancelled) return;
    const model = S.finder?.model || "teeth";
    if (error.gpu) setFinder({ phase: "ask", model, gpuFailed: true, message: `The GPU stopped (${error.message.replace(/^GPU \w+ failed \((.*)\)$/s, "$1").slice(0, 90)}). Try the CPU.` });
    else if (error.memory) setFinder({ phase: "error", model, message: "Not enough free memory. Close some apps and try again." });
    else setFinder({ phase: "error", model, message: error.message });
  }
}
function sameGrid(file, meta) {
  const sizes = (name) => modelGrid(MODELS[name], meta.shape, meta.spacing_mm).map((g) => g.size).join("x");
  return file.header.teeth.shape.join("x") === sizes("teeth") && (!file.pulp || file.header.pulp.shape.join("x") === sizes("pulp"));
}
async function saveResults() {
  if (!S.result?.teeth) return;
  const grid = (name) => modelGrid(MODELS[name], S.meta.shape, S.meta.spacing_mm).map((g) => g.size), { fingerprint, teeth, pulp, models } = S.result;
  const blob = await encodeResults({ fingerprint, shape: S.meta.shape, spacing: S.meta.spacing_mm, models, teeth, teethShape: grid("teeth"), pulp, pulpShape: pulp ? grid("pulp") : null });
  const link = document.createElement("a"); link.href = URL.createObjectURL(blob); link.download = `${S.scanName.replace(/\.zip$/i, "") || "scan"} teeth.dentalct`;
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(link.href), 10000);
  status(`Saved ${link.download} (${(blob.size / 1e6).toFixed(1)} MB). Open it with the scan next time.`);
}

// ---------- opening files ----------
async function decodeScan(files) {
  const worker = new Worker("./worker.js?v=20270101d", { type: "module" });
  try {
    return await new Promise((resolve, reject) => {
      worker.onerror = (event) => reject(new Error(event.message || "the decoder failed"));
      worker.onmessage = ({ data }) => {
        if (data.error) { reject(Object.assign(new Error(data.error), { xray: data.xray, many: data.many })); return; }
        if (data.progress) $("#progress").value = data.progress;
        if (!data.done) return;
        if (!(data.vol instanceof Int16Array) || !Array.isArray(data.meta?.shape) || data.vol.length !== data.meta.shape.reduce((a, b) => a * b, 1)) { reject(new Error("the decoder returned inconsistent data")); return; }
        resolve({ volume: data.vol, meta: data.meta, notes: data.notes });
      };
      worker.postMessage(files);
    });
  } finally { worker.terminate(); }
}
function showScan({ volume, meta, name, notes = [] }) {
  stopFinding(); setFinder(null); S.generation++; cache.clear();
  Object.assign(S, { volume, meta, scanName: name, sampler: makeSampler(volume, ...meta.shape), cutByScan: fieldOfView(volume, meta.shape), result: null, resultNote: "", pano: null, archFrame: null, arch: 0.5 });
  try { S.traced = meta.xml ? parseOverlays(meta.xml) : {}; } catch { S.traced = {}; }
  const fit = (points) => points.map((p) => p.map((v) => (v + 0.5) * (meta.xml_scale ?? 1) - 0.5)); // traced at full resolution
  S.traced = { arch: fit(S.traced.arch || []), canals: (S.traced.canals || []).map((c) => ({ ...c, points: fit(c.points) })) };
  for (const view of [...Object.values(views), panoView, obliqueView, ...cuts.map((c) => c.view)]) { view.fit(); view.setImage(null); view.rulers = []; }
  setWindow(Number.isFinite(meta.window_center) ? meta.window_center : 1048, meta.window_width > 0 ? meta.window_width : 4096);
  S.index = Object.fromEntries(PLANES.map((p, i) => [p, Math.floor(meta.shape[i] / 2)]));
  setAnatomy(null); S.busy = false; setTab("review"); status(notes.join(" "));
  const generation = S.generation; startView().then(() => { if (generation === S.generation) findTeeth(); });
}
async function loadScan(files) {
  const folder = files[0].path.split("/")[0], name = files.length > 1 && files[0].path.includes("/") ? folder : files[0].file.name;
  S.busy = true;
  try {
    updateUI(); $("#progress").hidden = false; $("#progress").value = 0; status("Opening…");
    // The current scan and any running work stay untouched until the new one has decoded.
    showScan({ ...await decodeScan(files), name });
  } catch (error) {
    S.example = ""; if (!error.xray) status(`Couldn't open ${name}: ${error.message}.`, true);
    else { status(`${error.many ? "Those are X-rays. Open them" : `${name} is a single X-ray. Open it`} on the `, true); const link = document.createElement("a"); link.href = "./xray/"; link.textContent = "X-ray page"; $("#status").append(link, "."); }
  }
  finally { S.busy = false; $("#progress").hidden = true; updateUI(); redraw(); }
}
// Everything in a drop, with folders opened up: [{file, path}].
async function droppedFiles(transfer) {
  const roots = [...transfer.items].map((item) => item.webkitGetAsEntry?.()).filter(Boolean); if (!roots.length) return [...transfer.files];
  const found = [], walk = async (entry) => {
    if (entry.isFile) { found.push({ file: await new Promise((resolve, reject) => entry.file(resolve, reject)), path: entry.fullPath.slice(1) }); return; }
    const reader = entry.createReader(); // hands out at most 100 entries at a time
    for (;;) { const list = await new Promise((resolve, reject) => reader.readEntries(resolve, reject)); if (!list.length) return; for (const child of list) await walk(child); }
  };
  for (const root of roots) await walk(root);
  return found;
}
// Accepts one scan (a zip, a folder, loose slices or a single volume file) and/or a .dentalct results file.
async function openFiles(list) {
  const files = [...(list || [])].map((f) => f.path ? f : { file: f, path: f.webkitRelativePath || f.name }); if (!files.length || S.busy) return;
  const kinds = await Promise.all(files.map(({ file }) => files.length < 5 || /\.dentalct$/i.test(file.name) ? looksLikeResults(file) : false)), scans = files.filter((_, i) => !kinds[i]), results = files.filter((_, i) => kinds[i]).map((f) => f.file);
  if (scans.filter(({ file }) => /\.zip$/i.test(file.name)).length > 1 || results.length > 1) { status("Open one scan at a time, with its .dentalct file if you have one.", true); return; }
  if (results.length) {
    try { S.pendingResults = await decodeResults(results[0]); }
    catch (error) { status(`Couldn't open ${results[0].name}: ${error.message}.`, true); if (!scans.length) return; }
  }
  if (scans.length) await loadScan(scans); else if (S.volume) findTeeth(); else updateUI();
}

// ---------- interface state ----------
function setTab(tab) {
  if (tab === "panoramic" && S.traced.arch.length < 2) return;
  S.tab = tab;
  for (const b of $$("[data-tab]")) { const on = b.dataset.tab === tab; b.setAttribute("aria-selected", String(on)); b.tabIndex = on ? 0 : -1; }
  for (const id of ["review", "panoramic", "oblique"]) $(`#${id}`).hidden = id !== tab;
  S.view?.setActive(tab === "review");
  updateUI(); redraw();
  if (tab === "panoramic") requestAnimationFrame(() => { framePanoramic(); redraw(); });
}
function updateUI() {
  const loaded = !!S.volume, found = !!S.anatomy?.teeth.length;
  $("#drop").hidden = $("#site").hidden = loaded; for (const id of ["#workspace", "#tabs", "#tools", "#open"]) $(id).hidden = !loaded;
  $("#open").disabled = $("#choose").disabled = $("#choose-folder").disabled = $("#example").disabled = S.busy; $("#pending-results").hidden = !S.pendingResults || loaded;
  for (const e of $$(".needs-teeth")) e.hidden = !found;
  const flat = S.traced.arch.length < 2, tab = $("[data-tab=panoramic]"); tab.disabled = flat; tab.title = flat ? "Needs the teeth found first" : "";
  // Only offer what affects the tab in view.
  $("#tracing-row").hidden = !S.traced.canals.length || S.tab !== "panoramic"; $("#follow-row").hidden = $("#isolate-row").hidden = S.tab !== "review";
  const review = $("#review"), grid = review.classList.contains("grid"); $("#layout").hidden = S.tab !== "review"; $("#layout").setAttribute("aria-pressed", String(grid));
  for (const b of $$("[data-show]")) b.setAttribute("aria-pressed", String(b.dataset.show === review.dataset.main)); $("#switcher").hidden = S.tab !== "review";
  $("#cut-note").hidden = !S.cutByScan || S.look === "xray" || !S.view || (!!S.selected && S.look !== "bone" && $("#isolate").checked && !S.anatomy.tooth(S.selected)?.cut);
  $("#hint").hidden = !S.ruler; $("#hint").textContent = S.tab === "panoramic" ? "Drag on a cross-section to measure" : "Drag on a slice to measure";
  for (const b of $$("[data-look]")) { b.setAttribute("aria-pressed", String(b.dataset.look === S.look)); if (b.dataset.look === "pulp") b.disabled = !S.anatomy?.pulp; }
  $("#show-pulp").disabled = !S.anatomy?.pulp; $("#pulp-state").textContent = found && !S.anatomy.pulp ? "(not found yet)" : "";
  $("#ghost-section").hidden = !found || S.look === "bone" || S.look === "xray" || S.tab !== "review";
  if (!sized()) S.ruler = false;
  $("#ruler").disabled = !sized(); $("#ruler").setAttribute("aria-pressed", String(S.ruler)); 
  $("#clear-rulers").hidden = ![...Object.values(views), obliqueView, ...cuts.map((c) => c.view)].some((v) => v.rulers.length);
  $("#save-results").hidden = !S.result?.teeth;
  $("#info").textContent = loaded ? !sized() ? `${S.meta.model} · unknown scale` : `${S.meta.model} · ${mm(2).toFixed(2)} mm` : "";
  $("#safety-note").textContent = found ? "Automatic labels. Not a diagnosis." : "Not a diagnosis.";
  $("#about").hidden = !found; if (found) $("#sources").textContent = `${S.resultNote} Teeth and nerve canal: ${S.anatomy.sources.teeth}. Pulp: ${S.anatomy.sources.pulp}. The canal is the channel in the bone; the nerve itself doesn't show on CT.`.trim();
  updateCard(); updateFinder();
}

// ---------- events ----------
makeSliceViews(); makePanoViews();
obliqueView = new View2D($("#oc"), { mm: () => { const pixel = Math.min(mm(0), mm(1), mm(2)); return [pixel, pixel]; }, contextKey: () => `oblique|${$("#az").value}|${$("#el").value}|${$("#od").value}|${Object.values(S.index)}`, tool: () => S.ruler ? "ruler" : "", measured: updateUI, level, step: (n) => { $("#od").value = +$("#od").value + n * 0.25; redraw(); }, overlay(context, view) { 
  if (view.lines) drawOutlines(context, view, view.lines);
  // Name each edge after the body direction it mostly points to.
  const [w, h] = view.size, font = "600 13px system-ui, sans-serif", side = (v) => { const a = [0, 1, 2].sort((p, q) => Math.abs(v[q]) - Math.abs(v[p]))[0]; return ["SI", "PA", "LR"][a][v[a] > 0 ? 0 : 1]; }, { du, dv } = view.section, back = (v) => v.map((n) => -n);
  view.text(context, side(back(du)), 12, h / 2, { font }); view.text(context, side(du), w - 12, h / 2, { font, align: "right" });
  view.text(context, side(back(dv)), w / 2, 16, { font, align: "center" }); view.text(context, side(dv), w / 2, h - 14, { font, align: "center" }); if (sized()) view.scaleBar(context);
} });
$("#choose-folder").onclick = () => $("#folder").click();
$("#folder").onchange = (event) => { const files = [...event.target.files]; event.target.value = ""; openFiles(files); };
$("#open").onclick = $("#choose").onclick = $("#finder-open").onclick = () => $("#file").click();
// A public scan with its results, so that nothing has to be found and no models have to be downloaded.
$("#example").onclick = async () => {
  if (S.busy) return; S.busy = true; updateUI(); $("#progress").hidden = false; $("#progress").removeAttribute("value"); status("Downloading the example…"); let files = null;
  try { files = await Promise.all([["scan.nii.gz", "Example scan"], ["scan.dentalct", "Example scan.dentalct"]].map(async ([file, name]) => { const response = await fetch(`./example/${file}?v=20270101d`); if (!response.ok) throw new Error(); return new File([await response.blob()], name); })); } catch { status("The example didn't download.", true); }
  S.busy = false; $("#progress").hidden = true; updateUI(); if (files) { S.example = $("#showcase").dataset.show; await openFiles(files); } // opens in the look its preview had
};
$("#file").onchange = (event) => { const files = [...event.target.files]; event.target.value = ""; openFiles(files); };
addEventListener("dragover", (event) => { event.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", async (event) => {
  event.preventDefault(); document.body.classList.remove("dragging");
  try { openFiles(await droppedFiles(event.dataTransfer)); } catch (error) { status(`Couldn't read that: ${error.message}.`, true); }
});
$("#finder-action").onclick = () => findTeeth(S.finder?.backend || "cpu"); $("#finder-other").onclick = () => findTeeth("cpu");
$("#finder-cancel").onclick = () => { const model = S.finder?.model; stopFinding(); setFinder({ phase: "cancelled", model }); };
$("#save-results").onclick = saveResults;
$("#clear-saved").onclick = async () => { try { await clearSaved(); status("Saved data cleared."); } catch (error) { status(`Couldn't clear saved data: ${error.message}.`, true); } };
for (const b of $$("[data-example]")) b.onclick = () => { $("#showcase").dataset.show = b.dataset.example; for (const o of $$("[data-example]")) o.setAttribute("aria-pressed", String(o === b)); };
for (const b of $$("[data-tab]")) b.onclick = () => setTab(b.dataset.tab);
$("#tabs").addEventListener("keydown", (event) => {
  const d = { ArrowLeft: -1, ArrowRight: 1 }[event.key]; if (!d) return;
  const tabs = $$("[data-tab]").filter((t) => !t.disabled), next = tabs[(tabs.indexOf(document.activeElement) + d + tabs.length) % tabs.length];
  event.preventDefault(); setTab(next.dataset.tab); next.focus();
});
for (const b of $$("[data-look]")) b.onclick = () => { S.look = b.dataset.look; S.lookBefore = null; configureView(); updateUI(); };
for (const id of ["upper", "lower"]) $(`#${id}`).onclick = () => {
  const button = $(`#${id}`), other = $(id === "upper" ? "#lower" : "#upper"), on = button.getAttribute("aria-pressed") !== "true";
  button.setAttribute("aria-pressed", String(on)); if (!on) other.setAttribute("aria-pressed", "true"); configureView(); // never hide both
};
for (const b of $$("[data-show]")) b.onclick = () => showMain(b.dataset.show);
$("#layout").onclick = () => { $("#review").classList.toggle("grid"); if (S.selected) frameSlices(); updateUI(); redraw(); };
for (const b of $$("[data-view]")) b.onclick = () => S.view?.setView(b.dataset.view);
$("#fit").onclick = fitView; $("#clear-selection").onclick = () => selectTooth(0);
$("#previous-tooth").onclick = () => stepTooth(-1); $("#next-tooth").onclick = () => stepTooth(1);
$("#isolate").onchange = () => { configureView(); updateUI(); }; $("#context").oninput = $("#shell").oninput = configureView; $("#follow").onchange = frameSlices;
for (const id of ["show-outlines", "show-pulp", "show-canal", "show-tracing"]) $(`#${id}`).onchange = () => { configureView(); redraw(); };
$("#wc").oninput = $("#ww").oninput = () => setWindow(+$("#wc").value, +$("#ww").value);
for (const b of $$("[data-wc]")) b.onclick = () => setWindow(+b.dataset.wc, +b.dataset.ww);
$("#slab").oninput = () => { $("#slab-value").value = `${$("#slab").value} mm`; redraw(); }; $("#spacing").onchange = redraw;
for (const id of ["az", "el", "od"]) $(`#${id}`).oninput = redraw;
$("#reset-plane").onclick = () => { for (const id of ["az", "el", "od"]) $(`#${id}`).value = 0; redraw(); };
$("#ruler").onclick = () => { S.ruler = !S.ruler; updateUI(); };
$("#clear-rulers").onclick = () => { for (const v of [...Object.values(views), obliqueView, ...cuts.map((c) => c.view)]) v.clearRulers(); updateUI(); };
document.addEventListener("click", (event) => { for (const menu of $$(".menu[open]")) if (!menu.contains(event.target)) menu.open = false; });
// A GPU reset (another app, a driver timeout) drops the 3D view; it comes back when the GPU does.
$("#volume-canvas").addEventListener("webglcontextlost", (event) => { event.preventDefault(); S.view?.dispose(); S.view = null; sceneMessage("The GPU was reset. 3D will be back in a moment.", true); });
$("#volume-canvas").addEventListener("webglcontextrestored", () => { if (S.volume) startView(); });
addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || !S.volume) return;
  if (event.key === "Escape") {
    const menu = $(".menu[open]");
    if (menu) { menu.open = false; menu.querySelector("summary").focus(); } else if (S.ruler) { S.ruler = false; updateUI(); } else if (S.selected) selectTooth(0);
    return;
  }
  if (event.target.matches("select, input:not([type=range]):not([type=checkbox])")) return;
  const act = { o: () => $("#show-outlines").click(), n: () => stepTooth(1), p: () => stepTooth(-1), m: () => $("#ruler").click(), f: () => S.tab === "review" && fitView() }[event.key.toLowerCase()];
  if (act && (S.anatomy || "mf".includes(event.key.toLowerCase()))) act();
});
updateUI();

// Cross-origin isolation (via sw.js) lets the processor path use several threads. Pages loaded
// without the service worker reload once to pick it up; at most once per 30 s.
if ("serviceWorker" in navigator && isSecureContext) {
  navigator.serviceWorker.register("./sw.js").then(() => navigator.serviceWorker.ready).then(() => {
    if (self.crossOriginIsolated || S.volume || S.busy) return;
    const last = +sessionStorage.getItem("dentalct-isolation-reload") || 0;
    if (Date.now() - last > 30000) { sessionStorage.setItem("dentalct-isolation-reload", String(Date.now())); location.reload(); }
  }).catch(() => {});
}
if (new URLSearchParams(location.search).has("debug")) self.dentalct = Object.assign(S, { showScan, views });

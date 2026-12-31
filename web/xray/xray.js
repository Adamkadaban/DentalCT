import { View2D, outline } from "../view2d.mjs?v=20261231c";
import { decodeTiff, decodeBitmap, normalise, preshrink, readingPlan, lookAt, halfFloats } from "./image.mjs?v=20261231c";
import { MODEL } from "./model.mjs?v=20261231c";
import { isDicom, kindOf, readXray } from "../formats.mjs?v=20261231c";

const $ = (selector) => document.querySelector(selector), TEETH = "rgba(233,237,240,.55)", KINDS = MODEL.kinds, CHECK = Object.keys(KINDS).filter((k) => KINDS[k].range), WORK = Object.keys(KINDS).filter((k) => !KINDS[k].range);
const S = { films: [], current: null, picked: null, hovered: null, worker: null, queue: Promise.resolve(), level: 0.5, width: 1, clean: false };

const status = (message = "", error = false) => { $("#status").textContent = message; $("#status").classList.toggle("error", error); };
const visible = (kind) => !S.clean && $(`#show-${kind}`).checked, toCheck = (f) => !!KINDS[f.kind].range, weak = (f) => f.kind === "caries" && f.peak < 0.35, METAL = ["filling", "crown", "implant"];
// The slider runs from the strictest to the loosest useful setting.
const threshold = (kind, film) => { const { range, show } = { ...KINDS[kind], ...film.plan.panoramic && KINDS[kind].panoramic }; if (!range) return show; const at = $("#sensitivity").value / 50, i = at < 1 ? 0 : 1; return range[i] * (range[i + 1] / range[i]) ** (at - i); };
const passing = (film) => film.found?.filter((f) => f.peak >= threshold(f.kind, film)) || [];
// What is on the picture now, things to check first. Their place in the list is their number.
const shown = (film) => passing(film).filter((f) => visible(f.kind)).sort((a, b) => toCheck(b) - toCheck(a));

// ---------- picture ----------
function picture(film) {
  const { width, height, image } = film, data = new ImageData(width, height), invert = $("#invert").checked, low = S.level - S.width / 2;
  const table = Uint8ClampedArray.from({ length: 256 }, (_, v) => { const t = ((v / 255 - low) / S.width) * 255; return invert ? 255 - Math.max(0, Math.min(255, t)) : t; });
  for (let p = 0, q = 0; p < image.length; p++, q += 4) { data.data[q] = data.data[q + 1] = data.data[q + 2] = table[image[p]]; data.data[q + 3] = 255; }
  const canvas = new OffscreenCanvas(width, height); canvas.getContext("2d").putImageData(data, 0, 0); return canvas;
}
const view = new View2D($("#image"), {
  mm: () => [1, 1], contextKey: () => "", zoomOnWheel: true, panOnDrag: true,
  level(dx, dy) { S.level = Math.max(0, Math.min(1, S.level + dy / 400)); S.width = Math.max(0.05, Math.min(3, S.width + dx / 300)); show(); },
  drawn: (v) => { $("#reset").hidden = v.zoom <= 1.01 && !v.center && S.width === 1 && S.level === 0.5; },
  point(u, v, event, phase) { if (phase === "click" && S.current?.found) { const f = nearest(u, v); if (f !== S.picked) pick(f, false); } },
  hover(p) { hover(p && S.current?.found ? nearest(...p) : null); },
  overlay(context) {
    const film = S.current; if (!film?.found) return;
    view.inImageSpace(context, (px) => {
      context.lineJoin = "round";
      if ($("#show-teeth").checked && !S.clean) { film.teethPath ||= outline(film.maps.tooth, film.width, film.height, 127.5, 0.5, 0.5); if (film.teethPath) { context.strokeStyle = TEETH; context.lineWidth = 1.25 * px; context.stroke(film.teethPath); } }
      const lit = (f) => f === S.picked || f === S.hovered, marks = shown(film).reverse().sort((a, b) => lit(a) - lit(b)); // things to check end up on top
      const metal = new Path2D(); metal.rect(0, 0, film.width, film.height); for (const f of passing(film)) if (METAL.includes(f.kind)) metal.addPath(f.path);
      for (const f of marks) {
        const on = lit(f), { color } = KINDS[f.kind], check = toCheck(f), faint = weak(f); context.setLineDash(faint ? [4 * px, 3 * px] : []);
        const width = on ? 2.5 : check && !faint ? 1.75 : 1.5;
        context.save(); if (check) context.clip(metal, "evenodd"); // shading would dull the metal
        if (check || on) { context.strokeStyle = `rgba(0,0,0,${on ? 0.6 : 0.4})`; context.lineWidth = (width + 1.75) * px; context.stroke(f.path); }
        if (check && !on && !faint && !maybeFilling(film, f)) { context.globalAlpha = 0.12; context.fillStyle = color; context.fill(f.path, "evenodd"); }
        context.restore(); context.strokeStyle = color; context.lineWidth = width * px; context.stroke(f.path);
      }
      context.setLineDash([]);
    });
    // Numbers sit just outside their own mark, on whichever side is free.
    const taken = [], list = shown(film), [w, h] = view.size, inside = (f, x, y) => { const [u, v] = view.toImage(x, y), [a, b, c, d] = f.box; return u > a && u < c && v > b && v < d && context.isPointInPath(f.path, u, v); };
    list.forEach((f, i) => {
      const on = f === S.picked || f === S.hovered, words = toCheck(f) ? `${i + 1}` : on ? KINDS[f.kind].one : ""; if (!words) return;
      const [left, top] = view.toScreen(f.box[0], f.box[1]), [right, bottom] = view.toScreen(f.box[2], f.box[3]); if (left > w || right < 0 || top > h || bottom < 0) return; // zoomed past it
      if (!toCheck(f)) { view.text(context, words, right + 6, top - 4, { color: "#fff", font: "600 13px system-ui, sans-serif" }); return; }
      const R = 9, spots = [[1, -1], [-1, -1], [1, 1], [-1, 1], [0, -1], [0, 1], [1, 0], [-1, 0]].map(([dx, dy]) => {
        const far = f.curves[0].reduce((best, p) => p[0] * dx + p[1] * dy > best[0] * dx + best[1] * dy ? p : best), [x, y] = view.toScreen(...far), n = Math.hypot(dx, dy); return [x + dx / n * (R + 5), y + dy / n * (R + 5)];
      });
      context.save(); context.setTransform(1, 0, 0, 1, 0, 0);
      const free = ([x, y]) => x > R && y > R && x < w - R && y < h - R && taken.every(([a, b]) => Math.hypot(a - x, b - y) > 2 * R + 2) && list.every((o) => !inside(o, x, y)), spot = spots.find(free) || spots[0].map((v, k) => Math.max(R + 1, Math.min((k ? h : w) - R - 1, v)));
      context.restore(); taken.push(spot); const [x, y] = spot, { color } = KINDS[f.kind];
      context.beginPath(); context.arc(x, y, R, 0, 2 * Math.PI); context.fillStyle = on ? color : "rgba(15,18,22,.88)"; context.fill(); context.lineWidth = 1.25; context.strokeStyle = color; context.stroke();
      context.font = "700 11px system-ui, sans-serif"; context.textAlign = "center"; context.textBaseline = "middle"; context.fillStyle = on ? "#14100a" : color; context.fillText(words, x, y + 0.5);
    });
  },
});
// The mark under a point, or the closest one within a fingertip of it.
function nearest(u, v) {
  const reach = 22 / view.scale[0]; let best = null, distance = reach;
  for (const f of shown(S.current)) { const [a, b, c, d] = f.box, away = Math.hypot(Math.max(a - u, 0, u - c), Math.max(b - v, 0, v - d)); if (away < distance) { distance = away; best = f; } }
  return best;
}
function show() { if (!S.current) return; view.setImage(picture(S.current)); view.draw(); }

// ---------- findings ----------
// A large dark patch right above a root canal filling is more often an old gray filling than a cavity:
// of the labelled shapes there in the held-out periapicals, 129 were fillings or crowns and 16 cavities.
function maybeFilling(film, f) {
  if (f.kind !== "caries" || film.plan.panoramic || f.size < 3000) return false;
  const reach = 85 / film.plan.factor, [a, b, c, d] = f.box;
  return passing(film).some((r) => r.kind === "root_filling" && r.box[0] < c && r.box[2] > a && Math.max(r.box[1] - d, b - r.box[3]) < reach);
}
function shape(f) {
  const path = new Path2D(), xs = f.curves.flatMap((c) => c.map((p) => p[0])), ys = f.curves.flatMap((c) => c.map((p) => p[1]));
  for (const curve of f.curves) { curve.forEach(([x, y], i) => i ? path.lineTo(x, y) : path.moveTo(x, y)); path.closePath(); }
  f.box = [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]; return path;
}
function hover(f) { if (f === S.hovered) return; S.hovered = f; for (const row of $("#findings").children) row.firstChild.classList.toggle("hover", !!f && row.mark === f); view.draw(); }
function pick(f, zoom = true) {
  S.picked = f; if (f) S.clean = false;
  if (f && zoom) { const [a, b, c, d] = f.box, m = Math.max(S.current.width, S.current.height) * 0.16; view.frame([a - m, b - m, c + m, d + m]); }
  for (const row of $("#findings").children) { row.firstChild.setAttribute("aria-pressed", String(row.mark === f)); if (row.mark === f) row.scrollIntoView({ block: "nearest" }); }
  view.draw();
}
function row(film, f, number) {
  const item = document.createElement("li"), button = document.createElement("button"), thumb = document.createElement("canvas"), text = document.createElement("div"), title = document.createElement("b"), note = document.createElement("span");
  const [a, b, c, d] = f.box, side = Math.max(c - a, d - b) * 1.2 + film.width * 0.05, within = (v, size) => size > side ? Math.max(side / 2, Math.min(size - side / 2, v)) : size / 2, cx = within((a + c) / 2, film.width), cy = within((b + d) / 2, film.height); thumb.width = thumb.height = 120;
  const context = thumb.getContext("2d"); context.scale(120 / side, 120 / side); context.translate(side / 2 - cx, side / 2 - cy); context.drawImage(view.image, 0, 0); context.lineJoin = "round"; if (weak(f)) context.setLineDash([side / 12, side / 18]);
  for (const [color, width] of [["rgba(0,0,0,.45)", 16], [KINDS[f.kind].color, 28]]) { context.strokeStyle = color; context.lineWidth = side / width; context.stroke(f.path); }
  const x = (a + c) / 2 / film.width, y = (b + d) / 2 / film.height; const either = maybeFilling(film, f); title.textContent = `${number}. ${either ? "Filling or cavity" : KINDS[f.kind].one}`;
  // The place in the picture, not in the mouth: X-rays usually show the patient's right on the left.
  note.textContent = `${y < 0.5 ? "Top" : "Bottom"} ${x < 0.4 ? "left" : x > 0.6 ? "right" : "middle"} of the picture${either ? ", next to a root canal filling" : f.kind === "caries" && !film.plan.panoramic ? `. ${MODEL.strength(f.peak)} to the model.` : ""}`;
  text.append(title, note); button.append(thumb, text); button.setAttribute("aria-pressed", String(f === S.picked)); item.mark = f; item.append(button);
  button.onclick = () => f === S.picked ? (view.fit(), pick(null)) : pick(f); button.onpointerenter = () => hover(f); button.onpointerleave = () => hover(null); return item;
}
function render() {
  const film = S.current; if (!film) return;
  const all = passing(film), list = all.filter((f) => toCheck(f) && $(`#show-${f.kind}`).checked), done = !!film.found; $("#working").hidden = done; $("#results").hidden = $("#layers").hidden = !done; $("#info").textContent = $("#film-name").textContent = film.name;
  if (done) {
    if (S.picked && !all.includes(S.picked)) S.picked = null;
    const teeth = film.hasTeeth, checks = all.filter(toCheck).length;
    $("#summary").textContent = !teeth ? "No teeth found" : checks ? `${checks} thing${checks === 1 ? "" : "s"} to check` : "No cavities or root tip problems marked";
    $("#summary-note").textContent = !teeth ? "Is this a dental X-ray?" : checks ? "Marks can be wrong, and problems can be missed. Not a diagnosis." : `That isn't an all-clear. ${film.plan.panoramic ? "On panoramics it misses about half of them" : "It can miss them"}. Not a diagnosis.`;
    $("#tips-note").hidden = film.plan.panoramic || all.some((f) => f.kind === "lesion"); $("#hide").setAttribute("aria-pressed", String(S.clean));
    $("#findings").replaceChildren(...list.map((f, i) => row(film, f, i + 1)));
    for (const kind in KINDS) { const n = all.filter((f) => f.kind === kind).length; $(`#count-${kind}`).textContent = n; $(`#show-${kind}`).closest("label").classList.toggle("none", !n); }
    const weaker = film.found.filter(toCheck).length - checks; $("#hidden-marks").textContent = weaker ? `${weaker} weaker hidden` : ""; $("#sensitivity").setAttribute("aria-valuetext", `${checks} shown, ${weaker} hidden`);
  } else {
    $("#working-title").textContent = film.failed ? "Couldn't read this X-ray" : film.reading ? "Reading the X-ray" : "Waiting"; $("#working-text").textContent = film.failed || (film.reading ? film.progress?.[0] || "" : "");
    $("#working-bar").hidden = !!film.failed || !film.reading; $("#retry").hidden = !film.failed; if (film.progress?.[1] === undefined) $("#working-bar").removeAttribute("value"); else $("#working-bar").value = film.progress[1];
  }
  for (const b of document.querySelectorAll("[data-kind]")) { b.setAttribute("aria-pressed", String((b.dataset.kind === "panoramic") === film.plan.panoramic)); b.disabled = !!film.reading; }
  $("#films").hidden = S.films.length < 2;
  for (const f of S.films) {
    const n = f.found ? passing(f).filter(toCheck).length : 0, state = f.failed ? "couldn't be read" : f.found ? `${n} to check` : "not read yet";
    f.tab.setAttribute("aria-current", String(f === film)); f.tab.setAttribute("aria-label", `${f.name}, ${state}`); f.tab.classList.toggle("failed", !!f.failed); f.badge.textContent = f.failed ? "!" : f.found ? n : "…"; f.badge.hidden = f.found && !n;
  }
  view.draw();
}
function select(film) { S.current = film; S.picked = S.hovered = null; resetView(); render(); }
function resetView() { S.level = 0.5; S.width = 1; $("#contrast").value = 50; view.fit(); show(); }

// ---------- reading ----------
// One film at a time. A failure ends the worker, so the next film starts with a fresh one.
function read(film) {
  return new Promise((resolve) => {
    const worker = S.worker ||= new Worker("./worker.js?v=20261231c", { type: "module" }), say = (text, value) => { film.progress = [text, value]; if (S.current === film) render(); };
    const fail = (message) => { film.failed = `${message[0].toUpperCase()}${message.slice(1)}.`; film.reading = false; worker.terminate(); if (S.worker === worker) S.worker = null; render(); resolve(); };
    film.failed = null; film.reading = true; say("Starting…");
    worker.onerror = (event) => { event.preventDefault(); fail(event.message || "the reader stopped"); };
    worker.onmessage = ({ data }) => {
      if (data.phase === "download") say(`Downloading the model, ${Math.round(data.share * MODEL.small.bytes / 1e6)} of ${Math.round(MODEL.small.bytes / 1e6)} MB`, data.share);
      if (data.phase === "run") say("", data.share);
      if (data.phase === "error") fail(data.message);
      if (data.phase === "done") {
        const { maps, found, provider } = data; Object.assign(film, { maps, provider, reading: false });
        let covered = 0; for (const v of maps.tooth) if (v > 127) covered++; film.hasTeeth = covered > maps.tooth.length * 0.01;
        for (const f of found) f.path = shape(f);
        film.found = found; render(); resolve();
      }
    };
    worker.postMessage({ image: film.image, width: film.width, height: film.height, ...film.plan, gpu: new URLSearchParams(location.search).get("gpu") !== "off" });
  });
}
function thumbnail(film) {
  const tab = document.createElement("button"), canvas = document.createElement("canvas"), badge = document.createElement("b"); canvas.height = 152; canvas.width = Math.round(152 * film.width / film.height);
  canvas.getContext("2d").drawImage(picture(film), 0, 0, canvas.width, canvas.height); tab.append(canvas, badge); tab.onclick = () => select(film); film.tab = tab; film.badge = badge; $("#films").append(tab);
}
let opening = 0, kindFile = null;
const kindWeights = () => kindFile ||= fetch("./kind.bin?v=20261231c").then((response) => { if (!response.ok) throw new Error("part of the page didn't download; reload it"); return response.arrayBuffer(); }).then(halfFloats).catch((error) => { kindFile = null; throw error; });
async function openFiles(files) {
  status(); opening++; let first = null;
  for (const file of files || []) {
    try {
      const head = new Uint8Array(await file.slice(0, 1024).arrayBuffer()), tiff = (head[0] === 0x49 && head[1] === 0x49 && head[2] === 42) || (head[0] === 0x4d && head[1] === 0x4d && head[3] === 42);
      if (["zip", "nifti", "gzip"].includes(kindOf(head, file.name))) throw new Error("it isn't a single X-ray. 3D scans open on the CT page");
      const full = tiff ? await decodeTiff(await file.arrayBuffer()) : isDicom(head) ? await readXray(new Uint8Array(await file.arrayBuffer())) : await decodeBitmap(file);
      if (full.width < 200 || full.height < 200 || full.width * full.height > 6e7) throw new Error("the image is too small or too large");
      // Phone photos have far more pixels than any X-ray; more than this only costs time.
      const { image, width, height } = preshrink(normalise(full.gray), full.width, full.height, Math.max(full.width, full.height) > 4800 ? 0.5 : 1);
      const look = lookAt(image, width, height, await kindWeights()), panoramic = full.panoramic ?? look.panoramic;
      const film = { name: file.name, width, height, image, look, plan: readingPlan(width, height, panoramic, look.size[+panoramic]) }; S.films.push(film);
      $("#drop").hidden = true; $("#workspace").hidden = $("#open").hidden = false; thumbnail(film);
      if (!first) select(first = film);
      S.queue = S.queue.then(() => read(film));
    } catch (error) { status(`Couldn't open ${file.name}: ${/source image|decode/i.test(error.message) ? "it isn't an image this browser can read" : error.message}.`, true); }
  }
  opening--; render();
}

// ---------- events ----------
for (const [list, kinds] of [["#check-kinds", CHECK], ["#work-kinds", WORK]]) $(list).append(...kinds.map((kind) => {
  const label = document.createElement("label"), box = document.createElement("input"), key = document.createElement("i"), count = document.createElement("span");
  label.className = "check"; box.type = "checkbox"; box.checked = true; box.id = `show-${kind}`; key.className = `key ${kind}`; count.id = `count-${kind}`; count.className = "count";
  label.append(box, key, KINDS[kind].many, count); box.onchange = () => { S.clean = false; render(); }; return label;
}));
$("#open").onclick = $("#choose").onclick = () => $("#file").click();
$("#file").onchange = (event) => { const files = [...event.target.files]; event.target.value = ""; openFiles(files); };
$("#example").onclick = async () => {
  opening++;
  try { await openFiles(await Promise.all([["./example.png", "Example bitewing"], ["./example-panoramic.jpg", "Example panoramic"]].map(async ([url, name]) => { const response = await fetch(url); if (!response.ok) throw new Error(); return new File([await response.blob()], name); }))); } catch { status("The examples didn't download.", true); } finally { opening--; }
};
addEventListener("dragover", (event) => { event.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (event) => { event.preventDefault(); document.body.classList.remove("dragging"); openFiles([...event.dataTransfer.files]); });
for (const b of document.querySelectorAll("[data-example]")) b.onclick = () => { $("#showcase").dataset.show = b.dataset.example; for (const o of document.querySelectorAll("[data-example]")) o.setAttribute("aria-pressed", String(o === b)); };
$("#sensitivity").oninput = render;
function reread(film) { Object.assign(film, { found: null, failed: null, progress: null, teethPath: null }); S.picked = null; render(); S.queue = S.queue.then(() => film.found || read(film)); }
$("#retry").onclick = () => reread(S.current);
for (const b of document.querySelectorAll("[data-kind]")) b.onclick = () => { const film = S.current, panoramic = b.dataset.kind === "panoramic"; if (film.plan.panoramic === panoramic) return; film.plan = readingPlan(film.width, film.height, panoramic, film.look.size[+panoramic]); reread(film); };
$("#contrast").oninput = () => { S.width = 4 ** ((50 - $("#contrast").value) / 50); show(); };
$("#show-teeth").onchange = () => { S.clean = false; render(); }; $("#hide").onclick = () => { S.clean = !S.clean; render(); }; $("#invert").onchange = () => { show(); render(); };
$("#reset").onclick = () => { resetView(); pick(null); }; $("#status").onclick = () => status();
addEventListener("keydown", (event) => {
  if (!S.current || event.ctrlKey || event.metaKey || event.target.matches("input[type=range]")) return;
  if (event.key.toLowerCase() === "h") { $("#hide").click(); return; }
  if (event.target === $("#image")) {
    const zoom = { "+": 1.25, "=": 1.25, "-": 0.8 }[event.key], move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
    if (event.key === "0") { resetView(); return; }
    if (zoom) { view.center ||= [S.current.width / 2, S.current.height / 2]; view.zoom = Math.max(1, Math.min(12, view.zoom * zoom)); if (view.zoom === 1) view.center = null; view.draw(); return; }
    if (move && view.zoom > 1) { event.preventDefault(); view.center = view.center.map((c, a) => c + move[a] * 60 / view.scale[a]); view.draw(); return; }
  }
  const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key], at = S.films.indexOf(S.current);
  if (step && S.films[at + step]) { event.preventDefault(); select(S.films[at + step]); } else if (event.key === "Escape") { view.fit(); pick(null); }
});
$("#quality").replaceChildren(...MODEL.quality.map((text) => { const p = document.createElement("p"); p.textContent = text; return p; }));
if ("serviceWorker" in navigator && isSecureContext) navigator.serviceWorker.register("../sw.js").then(() => navigator.serviceWorker.ready).then(() => {
  // Reload once for multithreading; see the end of app.js.
  if (self.crossOriginIsolated || S.films.length || opening) return;
  const last = +sessionStorage.getItem("dentalct-isolation-reload") || 0; if (Date.now() - last > 30000) { sessionStorage.setItem("dentalct-isolation-reload", String(Date.now())); location.reload(); }
}).catch(() => {});
if (new URLSearchParams(location.search).has("debug")) self.xray = Object.assign(S, { view });

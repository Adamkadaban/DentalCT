import { View2D, outline } from "../view2d.mjs?v=20270101d";
import { decodeTiff, decodeBitmap, normalise, preshrink, content, isPanoramic } from "./image.mjs?v=20270101d";
import { MODEL } from "./model.mjs?v=20270101d";
import { isDicom, kindOf, readXray } from "../formats.mjs?v=20270101d";
import { TOOTH_INFO } from "../autoseg.mjs?v=20270101d";
import { spell } from "./numbers.mjs?v=20270101d";

const $ = (selector) => document.querySelector(selector), TEETH = "rgba(233,237,240,.55)", KINDS = MODEL.kinds, check = (kind) => !!(KINDS[kind].range || KINDS[kind].check), CHECK = Object.keys(KINDS).filter(check), WORK = Object.keys(KINDS).filter((k) => !check(k));
const S = { films: [], current: null, picked: null, hovered: null, worker: null, queue: Promise.resolve(), level: 0.5, width: 1, clean: false };

const status = (message = "", error = false) => { $("#status").textContent = message; $("#status").classList.toggle("error", error); };
const visible = (kind) => !S.clean && $(`#show-${kind}`).checked, toCheck = (f) => check(f.kind), weak = (f) => f.kind === "caries" && f.peak < 0.35, METAL = ["filling", "crown", "implant"];
// The slider runs from the strictest to the loosest useful setting.
const threshold = (kind, film) => { const { range, show } = { ...KINDS[kind], ...film.plan.panoramic && KINDS[kind].panoramic }; if (!range) return show; const at = $("#sensitivity").value / 50, i = at < 1 ? 0 : 1; return range[i] * (range[i + 1] / range[i]) ** (at - i); };
const passing = (film) => film.found?.filter((f) => f.peak >= threshold(f.kind, film)) || [];
const numbered = (f) => spell(f.teeth || []);
// The list: on panoramics one entry per tooth, in the order of their numbers, on other films one per finding,
// with letters, because there a number would look like a tooth's.
function entries(film, marks) {
  const out = []; for (const f of marks) { const same = numbered(f) && out.find((g) => g.name === numbered(f)); if (same) same.marks.push(f); else out.push({ name: numbered(f), marks: [f] }); }
  if (!film.teeth) return out.map((g, i) => ({ ...g, name: i < 26 ? String.fromCharCode(65 + i) : `${i + 1}` }));
  return out.sort((a, b) => (parseInt(a.name) || 99) - (parseInt(b.name) || 99)).map((g) => ({ ...g, name: g.name || "•" }));
}
// How many teeth, or places without a number, these marks are about: one outline can cover several leftover roots.
const teethIn = (marks) => new Set(marks.flatMap((f, i) => f.teeth?.length ? f.teeth : [`none ${i}`])).size;
const teethAndPlaces = (marks) => { const teeth = new Set(marks.flatMap((f) => f.teeth || [])).size, other = marks.filter((f) => !f.teeth?.length).length; return [teeth && `${teeth} ${teeth === 1 ? "tooth" : "teeth"}`, other && `${other} ${teeth ? "other " : ""}${other === 1 ? "place" : "places"}`].filter(Boolean).join(" and "); };
const together = (f, g) => f === g || !!(f && g && toCheck(f) && toCheck(g) && numbered(f) && numbered(f) === numbered(g));
// What is on the picture now, things to check first.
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
      const lit = (f) => together(f, S.picked) || together(f, S.hovered), marks = shown(film).reverse().sort((a, b) => lit(a) - lit(b)); // things to check end up on top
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
    const taken = [], [w, h] = view.size, within = ([x, y]) => x > 0 && y > 0 && x < w && y < h; // taken: where words already are, and half their width and height
    const marks = shown(film), checks = marks.filter(toCheck), crowded = (x, y, half) => taken.some(([a, b, across, up]) => Math.abs(a - x) < across + half && Math.abs(b - y) < up + 6);
    const inside = (list, x, y) => { const [u, v] = view.toImage(x, y); context.save(); context.setTransform(1, 0, 0, 1, 0, 0); const on = list.some(({ box: [a, b, c, d], path }) => u > a && u < c && v > b && v < d && context.isPointInPath(path, u, v)); context.restore(); return on; };
    if (film.teeth && !S.clean && view.zoom <= 1.01 && !view.center) { // X-rays show the mouth from the front, so the patient's right is on the left
      const [l, t] = view.toScreen(0, 0), [r, b] = view.toScreen(film.width, film.height), low = t + (b - t) * 0.84, style = { color: "rgba(232,238,242,.8)", font: "500 12px system-ui, sans-serif" }; if (r - l > 600) { view.text(context, "Patient’s right", Math.max(l, 0) + 12, low, style); view.text(context, "Patient’s left", Math.min(r, w) - 12, low, { ...style, align: "right" }); }
    }
    // Numbers sit just outside their own mark, on whichever side is free. A lower tooth's sits below it if possible.
    const list = [...entries(film, checks), ...marks.filter((f) => !toCheck(f)).map((f) => ({ marks: [f] }))];
    // A tooth's number is repeated on marks that lie further from the first.
    const labels = list.flatMap(({ name, marks: [first, ...more] }) => [{ name, f: first }, ...more.filter((f) => { const [a, b] = [first, f].map((m) => view.toScreen((m.box[0] + m.box[2]) / 2, (m.box[1] + m.box[3]) / 2)); return Math.hypot(a[0] - b[0], a[1] - b[1]) > 48; }).map((f) => ({ name, f }))]).sort((a, b) => together(b.f, S.picked) - together(a.f, S.picked));
    labels.forEach(({ name, f }) => {
      const on = together(f, S.picked) || together(f, S.hovered), words = name || (on ? `${numbered(f) ? `#${numbered(f)} ` : ""}${KINDS[f.kind].one}` : ""); if (!words) return;
      const [left, top] = view.toScreen(f.box[0], f.box[1]), [right, bottom] = view.toScreen(f.box[2], f.box[3]); if (left > w || right < 0 || top > h || bottom < 0) return; // zoomed past it
      if (!toCheck(f)) { view.text(context, words, right + 6, top - 4, { color: "#fff", font: "600 13px system-ui, sans-serif" }); return; }
      context.font = "700 11px system-ui, sans-serif"; const R = 9, wide = Math.max(R, context.measureText(words).width / 2 + 5), up = film.teeth && f.teeth[0] > 16 ? 1 : -1, spots = [...f.teeth?.length > 1 ? [[0, up]] : [], [1, up], [-1, up], [0, up], [1, 0], [-1, 0], [1, -up], [-1, -up], [0, -up]].map(([dx, dy]) => {
        const far = f.curves[0].reduce((best, p) => p[0] * dx + p[1] * dy > best[0] * dx + best[1] * dy ? p : best), [x, y] = view.toScreen(...far), n = Math.hypot(dx, dy); return [x + dx / n * (wide + 5), y + dy / n * (R + 5)];
      });
      const apart = ([a, b, half], x, y) => Math.hypot(Math.max(0, Math.abs(a - x) - Math.max(0, half - R) - wide + R), b - y) > 2 * R + 2, others = checks.filter((o) => !together(o, f));
      const gap = (o, x, y) => o.curves.flat().reduce((least, p) => { const [a, b] = view.toScreen(...p); return Math.min(least, Math.hypot(Math.max(0, Math.abs(a - x) - wide), Math.max(0, Math.abs(b - y) - R))); }, Infinity);
      // Nearer to its own mark than to any other one. If there is no such place, it waits until the view is zoomed in.
      const free = ([x, y]) => x > wide && y > R && x < w - wide && y < h - R && taken.every((t) => apart(t, x, y)) && !inside(marks, x, y) && others.every((o) => gap(o, x, y) > Math.max(2, gap(f, x, y)));
      const spot = spots.find(free) || on && spots[0].map((v, k) => Math.max((k ? R : wide) + 1, Math.min((k ? h : w) - (k ? R : wide) - 1, v))); if (!spot) return;
      taken.push([...spot, wide, R]); const [x, y] = spot, { color } = KINDS[f.kind];
      context.beginPath(); context.roundRect(x - wide, y - R, 2 * wide, 2 * R, R); context.fillStyle = on ? color : "rgba(15,18,22,.88)"; context.fill(); context.lineWidth = 1.25; context.strokeStyle = color; context.stroke();
      context.textAlign = "center"; context.textBaseline = "middle"; context.fillStyle = on ? "#14100a" : color; context.fillText(words, x, y + 0.5);
    });
    if (film.teeth && $("#show-numbers").checked && !S.clean && view.scale[0] * film.width > 700) for (const { id, end } of film.teeth) {
      if (checks.some((f) => f.teeth.includes(id))) continue; // its own mark has the number
      const [x, v] = view.toScreen(...end), y = [9, -8, -22].map((d) => v + (id <= 16 ? -d : d)).find((y) => !crowded(x, y, 9) && ![-7, 7].some((s) => inside(checks, x + s, y))); if (y === undefined || !within([x, v])) continue; // too crowded until zoomed in
      taken.push([x, y, 8, 6]); view.text(context, `${id}`, x, y, { align: "center", color: "rgba(232,238,242,.85)", font: "600 11px system-ui, sans-serif" });
    }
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
function hover(f) { if (f === S.hovered) return; S.hovered = f; for (const row of $("#findings").children) row.firstChild.classList.toggle("hover", !!f && row.marks.includes(f)); view.draw(); }
function pick(f, zoom = true) {
  S.picked = f; if (f) S.clean = false;
  if (f && zoom) { const [a, b, c, d] = around(shown(S.current).filter((g) => together(f, g))), m = Math.max(S.current.width, S.current.height) * 0.16; view.frame([a - m, b - m, c + m, d + m]); }
  for (const row of $("#findings").children) { const on = row.marks.includes(f); row.firstChild.setAttribute("aria-pressed", String(on)); if (on) row.scrollIntoView({ block: "nearest" }); }
  view.draw();
}
const around = (marks) => [0, 1, 2, 3].map((i) => (i < 2 ? Math.min : Math.max)(...marks.map((f) => f.box[i])));
function row(film, { name, marks }) {
  const f = marks[0];
  const item = document.createElement("li"), button = document.createElement("button"), thumb = document.createElement("canvas"), text = document.createElement("div"), title = document.createElement("b"), note = document.createElement("span");
  const [a, b, c, d] = around(marks), side = Math.max(c - a, d - b) * 1.2 + film.width * 0.05, within = (v, size) => size > side ? Math.max(side / 2, Math.min(size - side / 2, v)) : size / 2, cx = within((a + c) / 2, film.width), cy = within((b + d) / 2, film.height); thumb.width = thumb.height = 120;
  const context = thumb.getContext("2d"); context.scale(120 / side, 120 / side); context.translate(side / 2 - cx, side / 2 - cy); context.drawImage(view.image, 0, 0); context.lineJoin = "round"; if (weak(f)) context.setLineDash([side / 12, side / 18]);
  for (const g of marks) for (const [color, width] of [["rgba(0,0,0,.45)", 16], [KINDS[g.kind].color, 28]]) { context.strokeStyle = color; context.lineWidth = side / width; context.stroke(g.path); }
  const x = (a + c) / 2 / film.width, y = (b + d) / 2 / film.height; const either = maybeFilling(film, f); title.textContent = `${name}. ${either ? "Filling or cavity" : KINDS[f.kind].one}`;
  // The place in the picture, not in the mouth: X-rays usually show the patient's right on the left.
  note.textContent = `${y < 0.5 ? "Top" : "Bottom"} ${x < 0.4 ? "left" : x > 0.6 ? "right" : "middle"} of the picture${either ? ", next to a root canal filling" : f.kind === "caries" && !film.plan.panoramic ? `. ${MODEL.strength(f.peak)} mark.` : ""}`;
  if (film.teeth) { // the tooth, and under it what was found on it
    const tooth = TOOTH_INFO.get(f.teeth[0]), counts = new Map(); for (const g of marks) counts.set(g.kind, (counts.get(g.kind) || 0) + 1);
    const many = f.teeth.length > 1, last = TOOTH_INFO.get(f.teeth.at(-1)), side = many ? tooth.anatomy.split(" ").slice(0, 2).filter((word) => last.anatomy.split(" ").includes(word)).join(" ") : tooth?.anatomy;
    title.textContent = tooth ? `#${name} ${side[0].toUpperCase()}${side.slice(1).replace("first", "1st").replace("second", "2nd").replace("third", "3rd")}` : "No tooth identified"; if (tooth) title.title = `FDI ${f.teeth.map((id) => TOOTH_INFO.get(id).fdi).join(", ")}`;
    note.replaceChildren(...[...counts].map(([kind, n]) => { const what = document.createElement("span"), key = document.createElement("i"); key.className = `dot ${kind}`; what.append(key, n > 1 ? `${n} ${KINDS[kind].many.toLowerCase()}` : many ? KINDS[kind].many : KINDS[kind].one); return what; })); note.className = "kinds";
  }
  text.append(title, note); button.append(thumb, text); button.setAttribute("aria-pressed", String(marks.includes(S.picked))); item.marks = marks; item.append(button);
  button.onclick = () => marks.includes(S.picked) ? (view.fit(), pick(null)) : pick(f); button.onpointerenter = () => hover(f); button.onpointerleave = () => hover(null); return item;
}
function render() {
  const film = S.current; if (!film) return;
  const all = passing(film), list = entries(film, all.filter((f) => toCheck(f) && $(`#show-${f.kind}`).checked)), done = !!film.found; $("#ask").hidden = !film.ask; $("#read-as").hidden = !!film.ask; $("#hide").hidden = !done; for (const id of ["#show-teeth", "#show-numbers"]) $(id).closest("label").hidden = !done; $("#working").hidden = done || !!film.ask; $("#results").hidden = $("#layers").hidden = !done; $("#info").textContent = $("#film-name").textContent = film.name;
  if (film.ask) { // the other kind is the likelier answer
    $("#ask p").textContent = film.plan.panoramic ? "It’s shaped like a panoramic, but the teeth are as large as on a bitewing." : "It’s shaped like a bitewing or periapical, but the teeth are as small as on a panoramic.";
    for (const b of document.querySelectorAll("[data-read-as]")) b.classList.toggle("primary", (b.dataset.readAs === "panoramic") !== film.plan.panoramic);
  }
  if (done) {
    if (S.picked && !all.includes(S.picked)) S.picked = null;
    const teeth = film.hasTeeth, checks = all.filter(toCheck).length, n = entries(film, all.filter(toCheck)).length;
    $("#summary").textContent = !teeth ? "No teeth found" : checks ? `${film.teeth ? teethAndPlaces(all.filter(toCheck)) : `${n} ${n === 1 ? "thing" : "things"}`} to check` : "No cavities or root tip problems marked";
    $("#summary-note").textContent = !teeth ? "Is this a dental X-ray?" : checks ? "Marks can be wrong, and problems can be missed. Not a diagnosis." : `That isn't an all-clear. ${film.plan.panoramic ? "On panoramics it misses about half of them" : "It can miss them"}. Not a diagnosis.`;
    $("#tips-note").hidden = film.plan.panoramic || all.some((f) => f.kind === "lesion"); $("#hide").setAttribute("aria-pressed", String(S.clean));
    $("#findings").replaceChildren(...list.map((entry) => row(film, entry)));
    $("#show-numbers").closest("label").hidden = !film.teeth;
    for (const kind in KINDS) { const mine = all.filter((f) => f.kind === kind), n = kind === "stump" ? teethIn(mine) : mine.length; $(`#show-${kind}`).closest("label").hidden = !!KINDS[kind].only && (KINDS[kind].only === "panoramic") !== film.plan.panoramic; $(`#count-${kind}`).textContent = n; $(`#show-${kind}`).closest("label").classList.toggle("none", !n); }
    const weaker = film.found.filter(toCheck).length - checks; $("#hidden-marks").textContent = weaker ? `${weaker} weaker hidden` : ""; $("#sensitivity").setAttribute("aria-valuetext", `${checks} shown, ${weaker} hidden`);
  } else {
    $("#working-title").textContent = film.failed ? "Couldn't read this X-ray" : film.reading ? "Reading the X-ray" : "Waiting"; $("#working-text").textContent = film.failed || (film.reading ? film.progress?.[0] || "" : "");
    $("#working-bar").hidden = !!film.failed || !film.reading; $("#retry").hidden = !film.failed; if (film.progress?.[1] === undefined) $("#working-bar").removeAttribute("value"); else $("#working-bar").value = film.progress[1];
  }
  for (const b of document.querySelectorAll("[data-kind]")) { b.setAttribute("aria-pressed", String((b.dataset.kind === "panoramic") === film.plan.panoramic)); b.disabled = !!film.reading; }
  $("#films").hidden = S.films.length < 2;
  for (const f of S.films) {
    const n = f.found ? f.teeth ? teethIn(passing(f).filter(toCheck)) : entries(f, passing(f).filter(toCheck)).length : 0, state = f.failed ? "couldn't be read" : f.ask ? "which kind is it?" : f.found ? `${n} to check` : "not read yet";
    f.tab.setAttribute("aria-current", String(f === film)); f.tab.setAttribute("aria-label", `${f.name}, ${state}`); f.tab.classList.toggle("failed", !!f.failed); f.badge.textContent = f.failed ? "!" : f.ask ? "?" : f.found ? n : "…"; f.badge.hidden = f.found && !n;
  }
  view.draw();
}
function select(film) { S.current = film; S.picked = S.hovered = null; resetView(); render(); }
function resetView() { S.level = 0.5; S.width = 1; $("#contrast").value = 50; view.fit(); show(); }

// ---------- reading ----------
// One film at a time. A failure ends the worker, so the next film starts with a fresh one.
function read(film) {
  return new Promise((resolve) => {
    const worker = S.worker ||= new Worker("./worker.js?v=20270101d", { type: "module" }), say = (text, value) => { film.progress = [text, value]; if (S.current === film) render(); };
    const fail = (message) => { film.failed = `${message[0].toUpperCase()}${message.slice(1)}.`; film.reading = false; worker.terminate(); if (S.worker === worker) S.worker = null; render(); resolve(); };
    film.failed = null; film.ask = false; film.reading = true; say("Starting…");
    worker.onerror = (event) => { event.preventDefault(); fail(event.message || "the reader stopped"); };
    worker.onmessage = ({ data }) => {
      if (data.phase === "download") say(`Downloading the model, ${Math.round(data.share * data.bytes / 1e6)} of ${Math.round(data.bytes / 1e6)} MB`, data.share);
      if (data.phase === "run") say("", data.share);
      if (data.phase === "error") fail(data.message);
      if (data.phase === "ask") { film.ask = true; film.reading = false; render(); resolve(); } // its shape and its teeth don't fit together
      if (data.phase === "done") {
        const { maps, found, teeth, plan, size, provider } = data; Object.assign(film, { maps, teeth, plan, size, provider, reading: false });
        const [l, t, r, b] = film.inner; let covered = 0; for (const v of maps.tooth) if (v > 127) covered++; film.hasTeeth = !!teeth?.length || covered > (r - l) * (b - t) * 0.01;
        for (const f of found) f.path = shape(f);
        film.found = found; render(); resolve();
      }
    };
    worker.postMessage({ image: film.image, width: film.width, height: film.height, inner: film.inner, panoramic: film.plan.panoramic, sure: film.sure, gpu: new URLSearchParams(location.search).get("gpu") !== "off" });
  });
}
function thumbnail(film) {
  const tab = document.createElement("button"), canvas = document.createElement("canvas"), badge = document.createElement("b"); canvas.height = 152; canvas.width = Math.round(152 * film.width / film.height);
  canvas.getContext("2d").drawImage(picture(film), 0, 0, canvas.width, canvas.height); tab.append(canvas, badge); tab.onclick = () => select(film); film.tab = tab; film.badge = badge; $("#films").append(tab);
}
let opening = 0;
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
      const inner = content(image, width, height), film = { name: file.name, width, height, image, inner, plan: { panoramic: full.panoramic ?? isPanoramic(inner) }, sure: full.panoramic !== undefined }; S.films.push(film);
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
  try { await openFiles(await Promise.all([["./example-panoramic.jpg", "Example panoramic"], ["./example-periapical.jpg", "Example periapical"], ["./example.png", "Example bitewing"]].map(async ([url, name]) => { const response = await fetch(url); if (!response.ok) throw new Error(); return new File([await response.blob()], name); }))); } catch { status("The examples didn't download.", true); } finally { opening--; }
};
addEventListener("dragover", (event) => { event.preventDefault(); document.body.classList.add("dragging"); });
addEventListener("dragleave", (event) => { if (!event.relatedTarget) document.body.classList.remove("dragging"); });
addEventListener("drop", (event) => { event.preventDefault(); document.body.classList.remove("dragging"); openFiles([...event.dataTransfer.files]); });
for (const b of document.querySelectorAll("[data-example]")) b.onclick = () => { $("#showcase").dataset.show = b.dataset.example; for (const o of document.querySelectorAll("[data-example]")) o.setAttribute("aria-pressed", String(o === b)); };
$("#sensitivity").oninput = render;
function reread(film) { Object.assign(film, { ask: false, found: null, teeth: null, failed: null, progress: null, teethPath: null }); S.picked = null; render(); S.queue = S.queue.then(() => film.found || read(film)); }
$("#retry").onclick = () => reread(S.current);
const readAs = (panoramic) => { const film = S.current; if (film.plan.panoramic === panoramic && !film.ask) return; film.plan = { panoramic }; film.sure = true; reread(film); };
for (const b of document.querySelectorAll("[data-kind]")) b.onclick = () => readAs(b.dataset.kind === "panoramic");
for (const b of document.querySelectorAll("[data-read-as]")) b.onclick = () => readAs(b.dataset.readAs === "panoramic");
$("#contrast").oninput = () => { S.width = 4 ** ((50 - $("#contrast").value) / 50); show(); };
$("#show-teeth").onchange = $("#show-numbers").onchange = () => { S.clean = false; render(); }; $("#hide").onclick = () => { S.clean = !S.clean; render(); }; $("#invert").onchange = () => { show(); render(); };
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

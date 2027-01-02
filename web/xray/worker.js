// Reads an X-ray on this device, with one network: the one for small films or the one for panoramics. It finds
// everything the page shows, and also tells how large the teeth are and, on panoramics, which is which.
// In: {image: Uint8Array (normalised gray), width, height, panoramic, sure (somebody said so), inner (the part inside
// the margins)}. Out: progress, then "ask" if the teeth don't fit this kind of X-ray, or {maps: {caries, tooth, ...}
// (0..255, at image resolution), found, teeth (numbered, on panoramics), plan (how it was read), size (how long the
// picture is, in whole films)}.
import { preshrink, settle, regions, absorb, atRoots, readingPlan, sizeFrom, fits } from "./image.mjs?v=20270101d";
import { shapeOf } from "./shape.mjs?v=20270101d";
import { overview, together, findTeeth, numbersAt, listTeeth, withRoots } from "./numbers.mjs?v=20270101d";
import { MODEL } from "./model.mjs?v=20270101d";
const CACHE = "dentalct-models-v1", ready = new Map();

async function modelBytes(model) {
  const url = new URL(model.url, import.meta.url).href, cache = self.caches ? await caches.open(CACHE).catch(() => null) : null;
  const check = async (buffer) => [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))].map((b) => b.toString(16).padStart(2, "0")).join("") === model.sha256;
  const kept = await (await cache?.match(url))?.arrayBuffer(); if (kept && await check(kept)) return kept;
  const response = await fetch(url); if (!response.ok) throw new Error(`the model didn't download (${response.status})`);
  const reader = response.body.getReader(), buffer = new Uint8Array(model.bytes); let loaded = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; if (loaded + value.length > buffer.length) throw new Error("the model file is damaged"); buffer.set(value, loaded); loaded += value.length; postMessage({ phase: "download", share: loaded / model.bytes, bytes: model.bytes }); }
  if (!await check(buffer)) throw new Error("the model file is damaged");
  await cache?.put(url, new Response(buffer.slice())).catch(() => {});
  return buffer.buffer;
}
async function start(model, gpu) {
  const ort = await import("../vendor/ort/ort.webgpu.min.mjs?v=20270101d");
  ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href; ort.env.logLevel = "error";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 2)) : 1;
  const bytes = new Uint8Array(await modelBytes(model));
  const open = async (provider) => {
    const session = await ort.InferenceSession.create(bytes, { executionProviders: [provider], graphOptimizationLevel: "all" });
    const run = async (tile, wanted) => { const out = {}; for (const [name, t] of Object.entries(await session.run({ image: new ort.Tensor("float32", tile, [1, 1, model.tile, model.tile]) }, wanted))) { out[name] = await t.getData(); t.dispose?.(); } return out; };
    return { run, provider };
  };
  if (gpu && await navigator.gpu?.requestAdapter().catch(() => null)) try { const s = await open("webgpu"); await s.run(new Float32Array(model.tile ** 2), ["size"]); return s; } catch { /* use the processor */ }
  return open("wasm");
}

const open = (model, gpu) => { if (!ready.has(model)) ready.set(model, start(model, gpu)); return ready.get(model).catch((error) => { ready.delete(model); throw error; }); };

// Overlapping tiles over the part that holds the teeth. Returns every map at that size, and what each tile says about the size of the teeth.
async function readTiles(session, model, { image, width, height }, { factor, area: [ax, ay, bx, by] }) {
  const TILE = model.tile, STEP = TILE * 3 / 4, W = Math.max(TILE, Math.round((bx - ax) * factor)), H = Math.max(TILE, Math.round((by - ay) * factor)), count = model.channels, sizes = [];
  const small = preshrink(image, width, height, factor), at = (x, y) => small.image[Math.min(small.height - 1, Math.max(0, y)) * small.width + Math.min(small.width - 1, Math.max(0, x))];
  const inside = (x, y) => x < (bx - ax) * factor && y < (by - ay) * factor;
  const sample = (x, y) => { const u = ((x + 0.5) / factor + ax) / small.scale - 0.5, v = ((y + 0.5) / factor + ay) / small.scale - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j; return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b; };
  const starts = (n) => { const count = Math.ceil((n - TILE) / STEP) + 1; return Array.from({ length: count }, (_, i) => count > 1 ? Math.round(i * (n - TILE) / (count - 1)) : 0); };
  const xs = starts(W), ys = starts(H), ramp = Float32Array.from({ length: TILE }, (_, i) => Math.min(1, (Math.min(i, TILE - 1 - i) + 1) / 64));
  const sums = Array.from({ length: count }, () => new Float32Array(W * H)), weight = new Float32Array(W * H), tile = new Float32Array(TILE * TILE); let done = 0;
  for (const y0 of ys) for (const x0 of xs) {
    for (let y = 0, p = 0; y < TILE; y++) for (let x = 0; x < TILE; x++, p++) tile[p] = ((inside(x0 + x, y0 + y) ? sample(x0 + x, y0 + y) / 255 : 0) - MODEL.mean) / MODEL.std;
    const { maps, size } = await session.run(tile, ["maps", "size"]); sizes.push(size);
    for (let y = 0, p = 0; y < TILE; y++) for (let x = 0, q = (y0 + y) * W + x0; x < TILE; x++, p++, q++) { const w = ramp[x] * ramp[y]; for (let c = 0; c < count; c++) sums[c][q] += maps[c * TILE * TILE + p] * w; weight[q] += w; }
    postMessage({ phase: "run", share: ++done / (xs.length * ys.length) });
  }
  const maps = sums.map((sum) => {
    const map = new Uint8Array(width * height), value = (x, y) => { const q = Math.min(H - 1, Math.max(0, y)) * W + Math.min(W - 1, Math.max(0, x)); return sum[q] / weight[q]; };
    for (let y = ay; y < by; y++) for (let x = ax; x < bx; x++) { const u = (x - ax + 0.5) * factor - 0.5, v = (y - ay + 0.5) * factor - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j; map[y * width + x] = Math.round((value(i, j) * (1 - a) + value(i + 1, j) * a) * (1 - b) + (value(i, j + 1) * (1 - a) + value(i + 1, j + 1) * a) * b); }
    return map;
  });
  return { maps, sizes };
}
// The whole jaw at once, for the tooth numbers.
async function readNumbers(session, picture, plan) {
  const view = overview({ ...picture, ...plan }, MODEL), looks = []; for (const look of view.looks) looks.push(await session.run(look, ["numbers", "size"]));
  return { view, looks: looks.map((l) => l.numbers), sizes: looks.map((l) => l.size) };
}
// The picture is first taken for a whole film. If its teeth turn out larger or smaller, as on a crop or a screenshot,
// it is read again at their size. If they don't fit this kind of X-ray at all, and nobody said which kind it is, returns null.
async function atRightSize(read, { width, height, panoramic, inner, sure }) {
  const planFor = (size) => readingPlan(width, height, panoramic, size, inner), first = await read(planFor(1)), size = sizeFrom(first.sizes), plan = planFor(size);
  return !sure && !fits(panoramic, size) ? null : { ...plan.films === 1 ? first : await read(plan), plan, size };
}

onmessage = async ({ data }) => {
  try {
    const { image, width, height, panoramic } = data, model = panoramic ? MODEL.panoramic : MODEL.small, session = await open(model, data.gpu), names = MODEL.maps.slice(0, model.channels);
    const first = await atRightSize((plan) => panoramic ? readNumbers(session, data, plan) : readTiles(session, model, data, plan), data); if (!first) { postMessage({ phase: "ask" }); return; }
    const { plan, size } = first, { factor } = plan;
    const out = panoramic ? (await readTiles(session, model, data, plan)).maps : first.maps;
    const maps = settle(Object.fromEntries(names.map((name, c) => [name, out[c]]))); let found = [], teeth = null;
    for (const kind of Object.keys(MODEL.kinds)) if (maps[kind]) for (const mark of regions(maps[kind], width, height, MODEL.low * 255, 25 / factor ** 2)) found.push({ kind, ...mark });
    if (!panoramic) { // panoramics were scored without these
      const tips = found.filter((m) => m.kind === "lesion"), real = new Set(atRoots(tips, maps.lesion, maps.tooth, image, width, height, factor));
      found = absorb(found.filter((m) => m.kind !== "lesion" || real.has(m)), maps, width);
    }
    let name = () => [];
    if (panoramic) {
      const { view } = first, seen = findTeeth(together(first.looks)); teeth = listTeeth(seen, view);
      name = (kind, pixels) => { const step = Math.max(1, Math.floor(pixels.length / 400)); return numbersAt(pixels.filter((_, i) => i % step === 0).map((p) => view.toView(p % width, Math.floor(p / width))), seen, { beside: kind === "lesion", several: kind === "crown" || kind === "stump" }); };
    }
    found = found.filter((mark) => {
      const own = MODEL.kinds[mark.kind], { edge, size, range, show } = { ...own, ...panoramic && own.panoramic }, map = maps[mark.kind];
      if (mark.peak < (range ? range[2] : show)) return false; // no setting shows it
      const level = Math.max(MODEL.low * 255, mark.peak * 255 * edge), core = mark.pixels.filter((p) => map[p] >= level);
      mark.size = core.length * factor ** 2; if (mark.size < size) return false;
      mark.curves = shapeOf({ image, maps, width, height, factor }, mark); mark.teeth = name(mark.kind, core); delete mark.pixels; return mark.curves.length > 0;
    });
    if (teeth?.length) found = withRoots(found, factor);
    postMessage({ phase: "done", maps, found, teeth, plan, size, provider: session.provider }, Object.values(maps).map((m) => m.buffer));
  } catch (error) { postMessage({ phase: "error", message: String(error?.message || error) }); }
};

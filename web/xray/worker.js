// Runs the X-ray model on this device. In: {image: Uint8Array (normalised gray), width, height,
// factor, area, panoramic}. Out: progress, then {maps: {caries, tooth, ...} (0..255, at image resolution), found,
// teeth (numbered, on panoramics)}.
import { preshrink, settle, regions, absorb, atRoots } from "./image.mjs?v=20270101c";
import { shapeOf } from "./shape.mjs?v=20270101c";
import { VIEW, overview, findTeeth, numbersAt, listTeeth, withRoots } from "./numbers.mjs?v=20270101c";
import { MODEL } from "./model.mjs?v=20270101c";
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
  const size = model.tile ? [model.tile, model.tile] : [VIEW.height, VIEW.width];
  const ort = await import("../vendor/ort/ort.webgpu.min.mjs?v=20270101c");
  ort.env.wasm.wasmPaths = new URL("../vendor/ort/", import.meta.url).href; ort.env.logLevel = "error";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 2)) : 1;
  const bytes = new Uint8Array(await modelBytes(model));
  const open = async (provider) => {
    const session = await ort.InferenceSession.create(bytes, { executionProviders: [provider], graphOptimizationLevel: "all" });
    const run = async (tile) => { const out = {}; for (const [name, t] of Object.entries(await session.run({ image: new ort.Tensor("float32", tile, [1, 1, ...size]) }))) { out[name] = await t.getData(); t.dispose?.(); } return out; };
    return { run, provider };
  };
  if (gpu && await navigator.gpu?.requestAdapter().catch(() => null)) try { const s = await open("webgpu"); await s.run(new Float32Array(size[0] * size[1])); return s; } catch { /* use the processor */ }
  return open("wasm");
}

const open = (model, gpu) => { if (!ready.has(model)) ready.set(model, start(model, gpu)); return ready.get(model).catch((error) => { ready.delete(model); throw error; }); };

onmessage = async ({ data }) => {
  try {
    const model = data.panoramic ? MODEL.panoramic : MODEL.small, TILE = model.tile, STEP = TILE * 3 / 4, session = await open(model, data.gpu), names = MODEL.maps.slice(0, model.channels);
    const { image, width, height, factor, area: [ax, ay, bx, by] } = data, W = Math.max(TILE, Math.round((bx - ax) * factor)), H = Math.max(TILE, Math.round((by - ay) * factor));
    const small = preshrink(image, width, height, factor), at = (x, y) => small.image[Math.min(small.height - 1, Math.max(0, y)) * small.width + Math.min(small.width - 1, Math.max(0, x))];
    const inside = (x, y) => x < (bx - ax) * factor && y < (by - ay) * factor;
    const sample = (x, y) => { const u = ((x + 0.5) / factor + ax) / small.scale - 0.5, v = ((y + 0.5) / factor + ay) / small.scale - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j; return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b; };
    const starts = (n) => { const count = Math.ceil((n - TILE) / STEP) + 1; return Array.from({ length: count }, (_, i) => count > 1 ? Math.round(i * (n - TILE) / (count - 1)) : 0); };
    const xs = starts(W), ys = starts(H), ramp = Float32Array.from({ length: TILE }, (_, i) => Math.min(1, (Math.min(i, TILE - 1 - i) + 1) / 64));
    const sums = names.map(() => new Float32Array(W * H)), weight = new Float32Array(W * H), tile = new Float32Array(TILE * TILE); let done = 0;
    for (const y0 of ys) for (const x0 of xs) {
      for (let y = 0, p = 0; y < TILE; y++) for (let x = 0; x < TILE; x++, p++) tile[p] = ((inside(x0 + x, y0 + y) ? sample(x0 + x, y0 + y) / 255 : 0) - MODEL.mean) / MODEL.std;
      const { maps } = await session.run(tile);
      for (let y = 0, p = 0; y < TILE; y++) for (let x = 0, q = (y0 + y) * W + x0; x < TILE; x++, p++, q++) { const w = ramp[x] * ramp[y]; for (let c = 0; c < sums.length; c++) sums[c][q] += maps[c * TILE * TILE + p] * w; weight[q] += w; }
      postMessage({ phase: "run", share: ++done / (xs.length * ys.length) });
    }
    const out = sums.map((sum) => {
      const map = new Uint8Array(width * height), value = (x, y) => { const q = Math.min(H - 1, Math.max(0, y)) * W + Math.min(W - 1, Math.max(0, x)); return sum[q] / weight[q]; };
      for (let y = ay; y < by; y++) for (let x = ax; x < bx; x++) { const u = (x - ax + 0.5) * factor - 0.5, v = (y - ay + 0.5) * factor - 0.5, i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j; map[y * width + x] = Math.round((value(i, j) * (1 - a) + value(i + 1, j) * a) * (1 - b) + (value(i, j + 1) * (1 - a) + value(i + 1, j + 1) * a) * b); }
      return map;
    });
    const maps = settle(Object.fromEntries(names.map((name, c) => [name, out[c]]))); let found = [], teeth = null;
    for (const kind of Object.keys(MODEL.kinds)) if (maps[kind]) for (const mark of regions(maps[kind], width, height, MODEL.low * 255, 25 / factor ** 2)) found.push({ kind, ...mark });
    if (!data.panoramic) { // panoramics were scored without these
      const tips = found.filter((m) => m.kind === "lesion"), real = new Set(atRoots(tips, maps.lesion, maps.tooth, image, width, height, factor));
      found = absorb(found.filter((m) => m.kind !== "lesion" || real.has(m)), maps, width);
    }
    let name = () => [];
    if (data.panoramic && MODEL.numbers.bytes) {
      const view = overview(data, MODEL), seen = findTeeth((await (await open(MODEL.numbers, data.gpu)).run(view.tile)).numbers); teeth = listTeeth(seen, view);
      name = (kind, pixels) => { const step = Math.max(1, Math.floor(pixels.length / 400)); return numbersAt(pixels.filter((_, i) => i % step === 0).map((p) => view.toView(p % width, Math.floor(p / width))), seen, { beside: kind === "lesion", several: kind === "crown" || kind === "stump" }); };
    }
    found = found.filter((mark) => {
      const own = MODEL.kinds[mark.kind], { edge, size, range, show } = { ...own, ...data.panoramic && own.panoramic }, map = maps[mark.kind];
      if (mark.peak < (range ? range[2] : show)) return false; // no setting shows it
      const level = Math.max(MODEL.low * 255, mark.peak * 255 * edge), core = mark.pixels.filter((p) => map[p] >= level);
      mark.size = core.length * factor ** 2; if (mark.size < size) return false;
      mark.curves = shapeOf({ image, maps, width, height, factor }, mark); mark.teeth = name(mark.kind, core); delete mark.pixels; return mark.curves.length > 0;
    });
    if (teeth?.length) found = withRoots(found, factor);
    postMessage({ phase: "done", maps, found, teeth, provider: session.provider }, Object.values(maps).map((m) => m.buffer));
  } catch (error) { postMessage({ phase: "error", message: String(error?.message || error) }); }
};

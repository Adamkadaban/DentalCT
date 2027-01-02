// Runs one tooth-finding model over a prepared volume, entirely on this device.
// Message in: {model, input: Float32Array (z-scored, model grid), shape, backend, ...}.
// Out: progress, then {top: Uint32Array}: per voxel best class | second << 8 | P(best) << 16 | P(second) << 24.
import { tileStarts, tileOwners, edgeFlush } from "./autoseg.mjs?v=20270101d";
import { requestGpu, createUNet, measureGpu } from "./unet-gpu.mjs?v=20270101d";

const CACHE = "dentalct-models-v1";

async function hex(buffer) {
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", buffer))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function modelBytes(model) {
  const url = new URL(model.url, import.meta.url).href;
  const cache = self.caches ? await caches.open(CACHE).catch(() => null) : null;
  const cached = await cache?.match(url);
  if (cached) {
    const buffer = await cached.arrayBuffer();
    if (await hex(buffer) === model.sha256) return buffer;
    await cache.delete(url);
  }
  const response = await fetch(url);
  if (!response.ok) throw new Error(`model download failed (${response.status})`);
  const reader = response.body.getReader(), parts = [];
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); loaded += value.length;
    postMessage({ phase: "download", loaded, total: model.bytes });
  }
  const buffer = new Uint8Array(loaded);
  let offset = 0;
  for (const part of parts) { buffer.set(part, offset); offset += part.length; }
  if (await hex(buffer.buffer) !== model.sha256) throw new Error("model file failed its integrity check");
  await cache?.put(url, new Response(buffer.slice().buffer, { headers: { "Content-Type": "application/octet-stream" } })).catch(() => {});
  return buffer.buffer;
}

function runPlan(shape, region, patch, step, trim = 0, flush = [null, null, null]) {
  const origin = region?.origin || [0, 0, 0], size = region?.size || shape;
  const padded = size.map((n, a) => Math.max(n, patch[a]));
  const starts = padded.map((n, a) => tileStarts(n, patch[a], step, trim, flush[a]));
  const owners = padded.map((n, a) => tileOwners(n, patch[a], starts[a]));
  return { origin, size, starts, owners, total: starts[0].length * starts[1].length * starts[2].length };
}

// Both runners take a tile and return packed top-two values.
async function gpuRunner(bytes, tiles, gentle) {
  const gpu = await requestGpu();
  for (const patch of tiles) {
    try {
      const net = await createUNet(gpu, new Uint8Array(bytes), patch);
      // Bursts stay under a display frame; on GPUs that also draw the desktop, leave gaps as well.
      return { patch, run: (tile) => net.run(tile, gentle ? { burstMs: 8, restMs: 4 } : { burstMs: 14 }), release: () => { net.destroy(); gpu.device.destroy(); } };
    } catch (error) { if (!error.memory || patch === tiles[tiles.length - 1]) { gpu.device.destroy(); throw error; } }
  }
}
async function cpuRunner(bytes, tiles) {
  const ort = await import("./vendor/ort/ort.webgpu.min.mjs?v=20270101d");
  ort.env.wasm.wasmPaths = new URL("./vendor/ort/", import.meta.url).href;
  // Leaves cores free for the rest of the computer.
  ort.env.wasm.numThreads = cpuThreads();
  ort.env.logLevel = "error";
  // Without the CPU arena a 64x160x160 tile peaks at ~0.9 GB instead of ~1.9 GB, at the same speed.
  const session = await ort.InferenceSession.create(new Uint8Array(bytes), { executionProviders: ["wasm"], enableCpuMemArena: false, enableMemPattern: true, graphOptimizationLevel: "all" });
  return {
    patch: tiles[0], release: () => session.release(),
    async run(tile) {
      const output = (await session.run({ image: new ort.Tensor("float32", tile, [1, 1, ...tiles[0]]) })).labels, labels = output.data;
      const top = new Uint32Array(labels.length);
      for (let i = 0; i < top.length; i++) top[i] = labels[i] | 0xff0000; // this path only knows the winner
      output.dispose?.();
      return top;
    },
  };
}
const cpuThreads = () => self.crossOriginIsolated ? Math.max(1, Math.min(8, (navigator.hardwareConcurrency || 2) - 2)) : 1;

// backend "gpu" | "cpu". tiles: candidates, largest first. region: optional {origin, size} sub-box
// of the model grid; voxels outside it stay 0.
async function run({ model, input, shape, backend, tiles, step, region = null, gentle = false }) {
  const bytes = await modelBytes(model);
  let runner;
  try { runner = backend === "gpu" ? await gpuRunner(bytes, tiles, gentle) : await cpuRunner(bytes, tiles); }
  catch (error) { throw backend === "gpu" ? Object.assign(new Error(`GPU setup failed (${error.message || error})`), { gpu: true }) : error; }
  const patch = runner.patch, flush = edgeFlush(input, shape, region, patch, model.trim || 0);
  // Smaller-than-planned tiles overlap by half so each voxel still sits near a tile centre.
  const plan = runPlan(shape, region, patch, String(patch) === String(model.fullTile) ? step : Math.min(step, 0.5), model.trim, flush);
  postMessage({ phase: "backend", provider: backend, threads: backend === "cpu" ? cpuThreads() : 0, tile: patch });
  const [P0, P1, P2] = patch, [Z, Y, X] = shape, [O0, O1, O2] = plan.origin, [S0, S1, S2] = plan.size;
  const top = new Uint32Array(Z * Y * X), tile = new Float32Array(P0 * P1 * P2);
  let done = 0;
  postMessage({ phase: "run", done, total: plan.total, provider: backend });
  try {
    for (let a = 0; a < plan.starts[0].length; a++) for (let b = 0; b < plan.starts[1].length; b++) for (let c = 0; c < plan.starts[2].length; c++) {
      const [s0, s1, s2] = [plan.starts[0][a], plan.starts[1][b], plan.starts[2][c]];
      tile.fill(0);
      for (let k = 0; k < P0 && s0 + k < S0; k++) for (let j = 0; j < P1 && s1 + j < S1; j++) {
        const from = ((O0 + s0 + k) * Y + O1 + s1 + j) * X + O2 + s2;
        tile.set(input.subarray(from, from + Math.min(P2, S2 - s2)), (k * P1 + j) * P2);
      }
      let data;
      try { data = await runner.run(tile); }
      catch (error) { throw backend === "gpu" ? Object.assign(new Error(`GPU inference failed (${error.message || error})`), { gpu: true }) : error; }
      for (let k = 0; k < P0 && s0 + k < S0; k++) {
        if (plan.owners[0][s0 + k] !== a) continue;
        for (let j = 0; j < P1 && s1 + j < S1; j++) {
          if (plan.owners[1][s1 + j] !== b) continue;
          const row = ((O0 + s0 + k) * Y + O1 + s1 + j) * X + O2, local = (k * P1 + j) * P2;
          for (let i = 0; i < P2 && s2 + i < S2; i++) if (plan.owners[2][s2 + i] === c) top[row + s2 + i] = data[local + i];
        }
      }
      postMessage({ phase: "run", done: ++done, total: plan.total, provider: backend });
    }
  } finally { await Promise.resolve(runner.release()).catch(() => {}); }
  return { top, provider: backend, tile: patch };
}

async function probe() {
  try {
    const gpu = await requestGpu();
    const rate = await measureGpu(gpu);
    gpu.device.destroy();
    return { rate };
  } catch { return null; }
}

onmessage = async ({ data }) => {
  if (data.probe) { postMessage({ phase: "probe", gpu: await probe() }); return; }
  try {
    const result = await run(data);
    postMessage({ phase: "done", ...result }, [result.top.buffer]);
  } catch (error) {
    const message = String(error?.message || error);
    const memory = !!error?.memory || /out of memory|Out of bounds memory|RangeError|Cannot enlarge memory|allocation|bad_alloc|OOM/i.test(message);
    postMessage({ phase: "error", message, memory, gpu: !!error?.gpu });
  }
};

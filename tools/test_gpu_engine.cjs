// The WebGPU engine (web/unet-gpu.mjs) must give the same labels as ONNX Runtime on the CPU.
// Needs a GPU; no scan required. node tools/test_gpu_engine.cjs
const assert = require("node:assert/strict");
const { serve, launch } = require("./browser.cjs");

(async () => {
  const server = await serve(), browser = await launch();
  try {
    const page = await browser.newPage(); await page.goto(`${server.url}/?debug`); await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 });
    const results = await page.evaluate(async () => {
      const { requestGpu, createUNet, measureGpu } = await import("./unet-gpu.mjs"), ort = await import("./vendor/ort/ort.webgpu.min.mjs");
      ort.env.wasm.wasmPaths = new URL("./vendor/ort/", location.href).href;
      const gpu = await requestGpu(), out = { f16: gpu.f16, macs_per_ms: Math.round(await measureGpu(gpu)) }, shape = [32, 96, 96], [Z, Y, X] = shape;
      // Two bright "teeth" with darker cores in noisy softer tissue, z-scored like a scan.
      const tile = new Float32Array(Z * Y * X); let seed = 7; const noise = () => (seed = seed * 16807 % 2147483647) / 2147483647 - 0.5;
      for (let k = 0, p = 0; k < Z; k++) for (let j = 0; j < Y; j++) for (let i = 0; i < X; i++, p++) { const d = Math.min(Math.hypot(j - 48, i - 34), Math.hypot(j - 48, i - 58)); tile[p] = (d < 3 ? 1 : d < 10 ? 3.2 : d < 22 ? 1.1 : -0.6) + noise() * 0.3; }
      for (const name of ["teeth", "pulp"]) {
        const bytes = new Uint8Array(await (await fetch(`./models/${name}.onnx`)).arrayBuffer());
        const session = await ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], enableCpuMemArena: false }), wanted = (await session.run({ image: new ort.Tensor("float32", tile.slice(), [1, 1, ...shape]) })).labels.data;
        const net = await createUNet(gpu, bytes, shape), got = await net.run(tile); await net.run(tile); const started = performance.now(); await net.run(tile);
        let same = 0, found = 0, agree = 0;
        for (let p = 0; p < got.length; p++) { const l = got[p] & 255; if (l === wanted[p]) same++; if (l || wanted[p]) { found++; if (l === wanted[p]) agree++; } }
        out[name] = { agreement: same / got.length, labelled: found, labelled_agreement: agree / found, ms: Math.round(performance.now() - started) }; net.destroy();
      }
      return out;
    });
    console.log(JSON.stringify(results, null, 2));
    // Half-precision rounding flips a few borderline voxels on this artificial shape; a real scan tile agrees on 99.99%.
  for (const name of ["teeth", "pulp"]) assert.ok(results[name].agreement > 0.995, `${name}: ${results[name].agreement}`);
    assert.ok(results.teeth.labelled > 1000, "the phantom should produce labels to compare");
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

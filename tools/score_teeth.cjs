// Compares the teeth the viewer draws with labelled scans: node tools/score_teeth.cjs <folder>
// The folder holds scan<n>.nii and mask<n>.nii (above 0 on teeth), of the same size. The number in the README is
// from the ten labelled full scans of STS-Tooth, doi:10.5281/zenodo.10597292. Their headers say 1 mm, but by the
// size of the teeth the voxels are 0.3 mm, and the labels of scans 4 and 5 are swapped. Both have to be put right first.
const fs = require("node:fs"), path = require("node:path");
const { serve, launch } = require("./browser.cjs");
(async () => {
  const folder = process.argv[2], names = fs.readdirSync(folder).filter((f) => /^scan.*\.nii$/.test(f) && fs.existsSync(path.join(folder, f.replace("scan", "mask")))), browser = await launch(), overlaps = [];
  try {
    for (const name of names) {
      const server = await serve({ "/mask.nii": path.join(folder, name.replace("scan", "mask")) }), context = await browser.newContext(), page = await context.newPage();
      await page.goto(`${server.url}/?debug`); await page.waitForFunction(() => self.crossOriginIsolated && self.dentalct, null, { timeout: 30000 }); await page.waitForTimeout(500);
      await page.locator("#file").setInputFiles(path.join(folder, name)); await page.waitForFunction(() => ["done", "error"].includes(dentalct.finder?.phase), null, { timeout: 1800000 });
      const { teeth, both, drawn, labelled } = await page.evaluate(async () => {
        const { readScan } = await import("./formats.mjs"), { modelGrid, MODELS } = await import("./autoseg.mjs"), bytes = new Uint8Array(await (await fetch("/mask.nii")).arrayBuffer());
        const { volume, meta } = await readScan([{ name: "mask.nii", bytes: async () => bytes, head: async () => bytes.subarray(0, 1024) }]), low = volume.reduce((a, b) => Math.min(a, b)), top = volume.reduce((a, b) => Math.max(a, b));
        const [, Y, X] = meta.shape, axes = modelGrid(MODELS.teeth, meta.shape, meta.spacing_mm).map((g, a) => Array.from(g.source, (s) => Math.min(meta.shape[a] - 1, Math.max(0, Math.round(s))))), { ids, teeth } = dentalct.anatomy, out = { teeth: teeth.length, both: 0, drawn: 0, labelled: 0 }; let q = 0;
        for (const z of axes[0]) for (const y of axes[1]) for (const x of axes[2]) { const want = volume[(z * Y + y) * X + x] > (low + top) / 2, have = ids[q++] > 0; if (want) out.labelled++; if (have) out.drawn++; if (want && have) out.both++; }
        return out;
      });
      overlaps.push(2 * both / (drawn + labelled)); console.log(name, teeth, "teeth, overlap (Dice)", overlaps.at(-1).toFixed(3), "| found", (both / labelled).toFixed(3), "| right", (both / drawn).toFixed(3)); await context.close(); server.close();
    }
  } finally { await browser.close(); }
  overlaps.sort((a, b) => a - b); const n = overlaps.length; console.log("median overlap", ((overlaps[(n - 1) >> 1] + overlaps[n >> 1]) / 2).toFixed(3), "lowest", overlaps[0].toFixed(3), "of", n);
})().catch((error) => { console.error(error); process.exit(1); });

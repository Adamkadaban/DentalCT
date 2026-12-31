// Opens every file format in Chrome, under the page's own content security policy.
// node tools/test_formats_ui.cjs [a real volume, e.g. scan.nii.gz]
const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path"), zlib = require("node:zlib");
const { serve, launch } = require("./browser.cjs");

(async () => {
  const fixtures = path.join(__dirname, "fixtures", "formats.json"), { volume, cases } = JSON.parse(fs.readFileSync(fixtures)), raw = [...new Int16Array(new Uint8Array(zlib.inflateSync(Buffer.from(volume, "base64"))).buffer)];
  const server = await serve({ "/formats.json": fixtures }), browser = await launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1500, height: 950 } })).newPage(), errors = [];
    page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    await page.goto(`${server.url}/?debug&gpu=off`); await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 });
    const wrong = await page.evaluate(async (raw) => {
      const { cases } = await (await fetch("/formats.json")).json(), version = document.querySelector("script[src]").src.split("?")[1], { readScan } = await import(`/formats.mjs?${version}`), wrong = [];
      const same = (name, where, v) => { const step = name.startsWith("12 bits") ? 2 : 1; if (v.length !== raw.length || raw.some((x, p) => Math.floor(x / step) * step !== v[p])) wrong.push(`${name} (${where}): different voxels`); };
      for (const name of Object.keys(cases)) {
        const bytes = Uint8Array.from(atob(cases[name]), (c) => c.charCodeAt(0));
        try { same(name, "page", (await readScan([{ name: "export.zip", bytes: async () => bytes }])).volume); } catch (e) { wrong.push(`${name} (page): ${e.message}`); }
        const worker = new Worker(`/worker.js?${version}`, { type: "module" });
        await new Promise((done) => { worker.onmessage = ({ data }) => { if (data.error) wrong.push(`${name} (worker): ${data.error}`); else if (data.done) same(name, "worker", data.vol); else return; done(); }; worker.onerror = (e) => { wrong.push(`${name} (worker): ${e.message}`); done(); }; worker.postMessage([{ file: new File([bytes], "export.zip"), path: "export.zip" }]); });
        worker.terminate();
      }
      return wrong;
    }, raw);
    assert.deepEqual(wrong, []); console.log(`${Object.keys(cases).length} variants open on the page and in the worker`);
    const film = { name: "film.png", mimeType: "image/png", buffer: fs.readFileSync(path.join(__dirname, "../web/xray/example.png")) };
    for (const [films, text] of [[[film], "film.png is a single X-ray. Open it on the X-ray page."], [[film, { ...film, name: "film2.png" }], "Those are X-rays. Open them on the X-ray page."]]) {
      await page.locator("#file").setInputFiles(films); await page.waitForFunction((t) => document.querySelector("#status").textContent === t, text); assert.equal(await page.locator("#status a").getAttribute("href"), "./xray/");
    }
    // The public example comes with its results, so it needs no models.
    const models = []; page.on("request", (r) => { if (/\.onnx/.test(r.url())) models.push(r.url()); });
    await page.click("#example"); await page.waitForFunction(() => dentalct.finder?.phase === "done", null, { timeout: 240000 });
    const example = await page.evaluate(() => ({ teeth: dentalct.anatomy.teeth.length, pulp: dentalct.anatomy.hasPulp, canal: dentalct.anatomy.hasCanal, look: dentalct.look })); assert.ok(example.teeth >= 28 && example.pulp && example.canal && example.look === "teeth", JSON.stringify(example)); assert.deepEqual(models, []); console.log("the example opens with", example.teeth, "teeth");
    if (process.argv[2]) {
      const began = Date.now(); await page.locator("#file").setInputFiles(process.argv[2]); await page.waitForFunction(() => dentalct.view?.settled || document.querySelector("#status").classList.contains("error"), null, { timeout: 180000 });
      assert.ok(await page.evaluate(() => !!dentalct.volume), await page.locator("#status").textContent()); console.log(path.basename(process.argv[2]), Date.now() - began, "ms to 3D");
    }
    assert.deepEqual(errors, []);
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

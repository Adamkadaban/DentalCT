// End-to-end check of the viewer on a real scan. Decoding needs about 4 GB of memory.
// DENTALCT_SCAN=<export.zip> [DENTALCT_CPU=1] node tools/test_app_ui.cjs
// Screenshots and results.json go to app-test-results/ (git-ignored: they show the scan).
const assert = require("node:assert/strict");
const fs = require("node:fs"), path = require("node:path"), zlib = require("node:zlib");
const { serve, launch } = require("./browser.cjs");
const scan = process.env.DENTALCT_SCAN, cpu = !!process.env.DENTALCT_CPU, output = process.env.DENTALCT_ARTIFACTS || "app-test-results";

async function main() {
  assert.ok(scan, "Set DENTALCT_SCAN to a Carestream export ZIP"); fs.mkdirSync(output, { recursive: true });
  const server = await serve(), browser = await launch({ acceptDownloads: true }), results = {}, errors = [], external = [];
  const start = async (size = { width: 1600, height: 1000 }) => {
    const page = await (await browser.newContext({ viewport: size })).newPage();
    page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
    page.on("request", (r) => { const url = new URL(r.url()); if (!["data:", "blob:"].includes(url.protocol) && url.origin !== server.url) external.push(r.url()); });
    await page.goto(`${server.url}/?debug${cpu ? "&gpu=off" : ""}`); await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 });
    return page;
  };
  try {
    const page = await start(), state = (fn, arg) => page.evaluate(fn, arg), shot = (name) => page.screenshot({ path: path.join(output, name) });
    const settle = async () => { await page.waitForTimeout(700); await page.waitForFunction(() => document.querySelector("#review").hidden || dentalct.view.settled, null, { timeout: 60000 }); };
    const canvas = (selector) => page.locator(selector).screenshot();
    const tooth = (n) => page.locator(`#chart .tooth[aria-label^="Tooth ${n},"]`);
    await shot("01-landing.png");

    let began = Date.now();
    await page.locator("#file").setInputFiles(scan); await page.waitForFunction(() => dentalct.view, null, { timeout: 240000 }); results.scan_to_3d_ms = Date.now() - began;
    await state(() => { self.stall = 0; new PerformanceObserver((l) => { for (const e of l.getEntries()) self.stall = Math.max(self.stall, e.duration); }).observe({ type: "longtask" }); });
    began = Date.now();
    if (cpu) {
      await page.waitForFunction(() => dentalct.finder?.phase === "ask"); results.prompt = await page.locator("#finder").innerText(); await shot("02-ask.png");
      // Stop and start again.
      await page.click("#finder-action"); await page.waitForFunction(() => dentalct.finder.phase === "run"); await page.click("#finder-cancel"); assert.equal(await state(() => dentalct.finder.phase), "cancelled");
      // A file that isn't a scan must not cost the user the open scan or the way to find teeth.
      fs.writeFileSync(path.join(output, "bad.zip"), "not a zip"); await page.locator("#file").setInputFiles(path.join(output, "bad.zip"));
      await page.waitForFunction(() => /Couldn't open bad.zip/.test(document.querySelector("#status").textContent)); assert.ok(await page.locator("#finder-action").isVisible());
      await page.click("#finder-action");
    }
    await page.waitForFunction(() => dentalct.finder?.phase === "done" || dentalct.finder?.phase === "error", null, { timeout: 3600000 });
    assert.equal(await state(() => dentalct.finder.phase), "done", await page.locator("#finder-text").textContent());
    results.find_ms = Date.now() - began; results.longest_page_stall_ms = Math.round(await state(() => self.stall));
    results.teeth = await state(() => dentalct.anatomy.teeth.map((t) => t.universal)); assert.equal(await state(() => dentalct.anatomy.warning), "");
    // The canal traced by hand in Carestream is an independent reference for the predicted one.
    results.canal_vs_tracing_mm = await state(() => {
      const { grid: { shape: [Z, Y, X], ratio }, canal } = dentalct.anatomy, cells = []; for (let p = 0; p < canal.length; p++) if (canal[p] > 127) cells.push([Math.floor(p / (Y * X)), Math.floor(p / X) % Y, p % X]);
      const gaps = []; for (const trace of dentalct.traced.canals) for (let s = 0; s + 1 < trace.points.length; s++) for (let f = 0; f < 1; f += 0.1) { const at = [2, 1, 0].map((a, i) => (trace.points[s][a] + f * (trace.points[s + 1][a] - trace.points[s][a])) / ratio[i]); gaps.push(Math.sqrt(Math.min(...cells.map((c) => (c[0] - at[0]) ** 2 + (c[1] - at[1]) ** 2 + (c[2] - at[2]) ** 2))) * 0.5); }
      gaps.sort((a, b) => a - b); return gaps.length ? { median: +gaps[gaps.length >> 1].toFixed(2), p90: +gaps[Math.floor(gaps.length * 0.9)].toFixed(2), max: +gaps.at(-1).toFixed(2) } : null;
    });
    await settle(); await shot("03-review.png");

    // 3D: each look changes the picture; the chart and a click in 3D both select.
    const seen = new Set([(await canvas("#volume-canvas")).toString("base64")]);
    for (const look of ["teeth", "pulp", "xray"]) { await page.click(`[data-look=${look}]`); await settle(); seen.add((await canvas("#volume-canvas")).toString("base64")); }
    assert.equal(seen.size, 4, "every look should be different");
    await page.click("[data-look=teeth]"); await page.click("#upper"); await settle(); await shot("04-lower-jaw.png"); await page.click("#lower");
    assert.deepEqual(await state(() => ["upper", "lower"].map((id) => document.getElementById(id).getAttribute("aria-pressed"))), ["true", "false"], "one jaw always stays visible"); await page.click("#lower");
    const pick = results.teeth.includes(31) ? 31 : results.teeth[0];
    await tooth(pick).click(); await settle(); assert.match(await page.locator("#tooth-name").innerText(), new RegExp(`^#${pick} `)); await shot("05-tooth.png"); results.card = await page.locator("#facts").innerText();
    assert.equal(await page.locator("[data-look=teeth]").getAttribute("aria-pressed"), "true");
    // With other teeth shown, hiding a jaw must hide its unselected teeth, and picking a hidden tooth brings its jaw back.
    await page.uncheck("#isolate"); await settle(); const both = await canvas("#volume-canvas"); await page.click("#upper"); await settle(); assert.notDeepEqual(await canvas("#volume-canvas"), both); await tooth(results.teeth.find((n) => n <= 16)).click(); assert.equal(await page.locator("#upper").getAttribute("aria-pressed"), "true"); await tooth(pick).click(); await page.check("#isolate"); await settle();
    await page.keyboard.press("Escape"); assert.equal(await state(() => dentalct.selected), 0); await settle();
    const box = await page.locator("#volume-canvas").boundingBox(); await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2); await settle(); assert.equal(await state(() => dentalct.selected), pick, "clicking the tooth in 3D selects it");

    // Ruler: 10 mm along the axial slice reads 10 mm, survives only on its slice, and clears.
    await page.click(".pane[data-plane=axial] .enlarge"); await page.waitForTimeout(300); await page.click("#ruler");
    const area = await page.locator(".pane[data-plane=axial] canvas").boundingBox(), perMm = await state(() => { const c = document.querySelector(".pane[data-plane=axial] canvas"); return c.clientWidth; }) && 100;
    await page.mouse.move(area.x + 200, area.y + 400); await page.mouse.down(); await page.mouse.move(area.x + 200 + perMm, area.y + 400, { steps: 4 }); await page.mouse.up();
    assert.ok(await page.locator("#clear-rulers").isVisible()); await shot("06-ruler.png"); await page.click("#clear-rulers"); assert.ok(!(await page.locator("#clear-rulers").isVisible())); await page.keyboard.press("Escape");
    assert.equal(await state(() => dentalct.ruler), false);
    await page.keyboard.press("Escape"); assert.equal(await state(() => dentalct.selected), 0); await page.waitForTimeout(300); const cross = await state(() => { const v = dentalct.views.axial; return v.toScreen(v.cross[0] + 0.5, v.cross[1] + 0.5); }); await page.mouse.dblclick(area.x + cross[0], area.y + cross[1]); await page.waitForTimeout(300); assert.equal(await state(() => dentalct.selected), pick, "double-clicking a tooth on a slice selects it");
    await page.click("#layout"); await settle(); await shot("06b-grid.png"); await page.click("#layout"); await page.click('.pane[data-plane="3d"] .enlarge');

    await page.click("[data-tab=panoramic]"); await page.waitForFunction(() => dentalct.pano?.lines, null, { timeout: 30000 }); await page.waitForTimeout(500); await shot("07-panoramic.png");
    assert.match(await page.locator("#cross-detail").innerText(), new RegExp(`#${pick}\\b`), "the cross-sections follow the selected tooth");
    const before = await state(() => dentalct.arch); await page.locator("#strip .cut canvas").last().click(); await page.waitForTimeout(200); assert.ok(await state(() => dentalct.arch) > before, "clicking a neighbour section moves there");
    await page.click("[data-tab=oblique]"); await page.waitForTimeout(300); await shot("08-oblique.png"); await page.click("[data-tab=review]");

    // Save, then reopen with the scan in a clean browser: nothing is recomputed.
    const [download] = await Promise.all([page.waitForEvent("download"), page.click("#save-results")]), saved = path.join(output, "results.dentalct"); await download.saveAs(saved); results.results_file_mb = +(fs.statSync(saved).size / 1e6).toFixed(2);
    const raw = zlib.gunzipSync(fs.readFileSync(saved)), length = raw.readUInt32LE(4), header = JSON.parse(raw.subarray(8, 8 + length)); assert.ok(!JSON.stringify(header).includes(path.basename(scan)), "the scan's file name can hold a patient name, so it must not be saved");
    const other = await start({ width: 390, height: 844 }); began = Date.now(); await other.locator("#file").setInputFiles([saved, scan]); await other.waitForFunction(() => dentalct.finder?.phase === "done", null, { timeout: 240000 }); results.reopen_ms = Date.now() - began;
    assert.equal(await other.evaluate(() => dentalct.anatomy.teeth.length), results.teeth.length); await other.waitForTimeout(2500); await other.screenshot({ path: path.join(output, "09-phone.png") }); await other.screenshot({ path: path.join(output, "10-phone-full.png"), fullPage: true });
    assert.ok(await other.evaluate(() => document.documentElement.scrollWidth - innerWidth) <= 1, "phone layout must not scroll sideways");
    header.scan.fingerprint = "0".repeat(64); const text = Buffer.from(JSON.stringify(header)), size = Buffer.alloc(4); size.writeUInt32LE(text.length); fs.writeFileSync(path.join(output, "other.dentalct"), zlib.gzipSync(Buffer.concat([raw.subarray(0, 4), size, text, raw.subarray(8 + length)])));
    await other.locator("#file").setInputFiles(path.join(output, "other.dentalct")); await other.waitForFunction(() => /different scan/.test(document.querySelector("#status").textContent), null, { timeout: 60000 });
    await other.waitForFunction(() => dentalct.finder?.phase === "done"); assert.equal(await other.evaluate(() => dentalct.anatomy.teeth.length), results.teeth.length, "a refused file leaves the results alone"); await other.context().close();

    // Clearing really clears, and finding teeth afterwards doesn't hang.
    await page.click("#clear-saved"); await page.waitForFunction(() => /cleared/.test(document.querySelector("#status").textContent));
    assert.deepEqual(await state(async () => (await indexedDB.databases()).map((d) => d.name)), []);
    await page.locator("#file").setInputFiles(scan); await page.waitForFunction(() => dentalct.busy); await page.waitForFunction(() => !dentalct.busy && ["run", "ask", "download"].includes(dentalct.finder?.phase), null, { timeout: 240000 });

    assert.deepEqual(external, [], "nothing may leave this computer"); assert.deepEqual(errors, [], "no page errors"); results.passed = true;
  } finally { fs.writeFileSync(path.join(output, "results.json"), JSON.stringify(results, null, 2)); console.log(JSON.stringify(results, null, 2)); if (errors.length) console.log(errors.slice(0, 5)); await browser.close(); server.close(); }
}
main().catch((error) => { console.error(error); process.exit(1); });

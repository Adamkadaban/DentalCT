// The X-ray page on its bundled example. DENTALCT_CPU=1 skips the GPU; DENTALCT_XRAYS=<folder>
// also opens your own files (screenshots stay in the git-ignored app-test-results/).
const assert = require("node:assert/strict"), fs = require("node:fs"), path = require("node:path");
const { serve, launch } = require("./browser.cjs"), { dicom } = require("./dicom_file.cjs");
const output = "app-test-results/xray", folder = process.env.DENTALCT_XRAYS;

(async () => {
  fs.mkdirSync(output, { recursive: true });
  const server = await serve(), browser = await launch(), errors = [], external = [], results = {};
  try {
    const page = await (await browser.newContext({ viewport: { width: 1600, height: 1000 } })).newPage(), shot = (name) => page.screenshot({ path: path.join(output, `${name}.png`) });
    page.on("pageerror", (e) => errors.push(e.message)); page.on("console", (m) => { if (m.type() === "error" && !/VerifyEachNodeIsAssigned/.test(m.text())) errors.push(m.text()); });
    page.on("request", (r) => { const url = new URL(r.url()); if (!["data:", "blob:"].includes(url.protocol) && url.origin !== server.url) external.push(r.url()); });
    await page.goto(`${server.url}/xray/?debug${process.env.DENTALCT_CPU ? "&gpu=off" : ""}`); await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 }); await page.waitForTimeout(500); await shot("1-landing");
    const began = Date.now(); await page.click("#example"); await page.waitForFunction(() => xray.films.length === 3 && xray.films.every((f) => f.found || f.failed), null, { timeout: 600000 }); results.example_ms = Date.now() - began;
    const open = async (name) => { await page.evaluate((n) => xray.films.find((f) => f.name === n).tab.click(), name); await page.waitForTimeout(200); };
    // The panoramic comes first: numbered teeth, one entry for each tooth, and existing work.
    assert.equal(await page.evaluate(() => xray.current.plan.panoramic), true); await shot("2-panoramic"); results.teeth = await page.evaluate(() => xray.current.teeth.length); assert.ok(results.teeth > 24 && results.teeth < 32, `${results.teeth} teeth`);
    for (const kind of ["filling", "crown", "root_filling"]) assert.ok(+(await page.locator(`#count-${kind}`).innerText()) > 0, `the panoramic has a ${kind}`);
    assert.deepEqual(await page.evaluate(() => xray.current.found.filter((f) => f.kind === "crown" && f.size > 2000).flatMap((f) => f.teeth).sort((a, b) => a - b)), [3, 7], "the crowns are on #3 and #7");
    await page.locator("#sensitivity").evaluate((e) => { e.value = 100; e.dispatchEvent(new Event("input")); }); const names = await page.locator("#findings b").allInnerTexts(), order = names.map((n) => parseInt(n.slice(1))).filter(Boolean); assert.ok(names.length > 1 && order.length === new Set(order).size && order.every((n, i) => !i || n > order[i - 1]), names.join("; "));
    await page.locator("#sensitivity").evaluate((e) => { e.value = 50; e.dispatchEvent(new Event("input")); });
    // The periapical has nothing about panoramics.
    await open("Example periapical"); await shot("2-periapical"); assert.equal(await page.evaluate(() => xray.current.plan.panoramic), false); assert.ok(+(await page.locator("#count-root_filling").innerText()) > 0, "the periapical has root canal fillings"); assert.ok(await page.locator("#show-impacted").isHidden() && await page.locator("#show-numbers").isHidden(), "nothing about panoramics here");
    await open("Example bitewing");
    assert.equal(await page.evaluate(() => !!xray.current.failed), false, await page.locator("#status").innerText()); results.provider = await page.evaluate(() => xray.current.provider); await page.waitForTimeout(400); await shot("2-example");
    const count = () => page.locator("#findings li").count(), range = (v) => page.locator("#sensitivity").evaluate((e, value) => { e.value = value; e.dispatchEvent(new Event("input")); }, v);
    const usual = results.example_marks = await count(); assert.ok(usual > 0, "the example has visible cavities");
    assert.match(await page.locator("#findings span").first().innerText(), /^Top right of the picture/); // not "upper right": that would be the patient's left
    await range(0); const few = await count(); await range(100); const many = await count(); assert.ok(few <= usual && usual <= many && few < many, `${few} ${usual} ${many}`); assert.equal(await page.locator("#hidden-marks").innerText(), "", "the loosest setting hides nothing"); await range(50);
    await page.locator("#findings button").first().click(); await page.waitForTimeout(200); assert.ok(await page.locator("#reset").isVisible(), "picking a finding zooms to it"); await shot("3-picked"); assert.equal(await page.locator("#findings button[aria-pressed=true]").count(), 1);
    await page.keyboard.press("Escape"); assert.ok(!(await page.locator("#reset").isVisible()));
    const mark = await page.evaluate(() => { const [a, b, c, d] = xray.current.found[0].box, r = document.querySelector("#image").getBoundingClientRect(), [x, y] = xray.view.toScreen((a + c) / 2, (b + d) / 2); return [r.left + x, r.top + y]; });
    await page.mouse.click(...mark); assert.equal(await page.locator("#findings button[aria-pressed=true] b").innerText().then((t) => t.slice(0, 2)), "A.", "clicking a mark picks its row"); await page.keyboard.press("Escape");
    // Fillings are counted and can be hidden, but don't join the numbered list of things to check.
    const fillings = +(await page.locator("#count-filling").innerText()); assert.ok(fillings > 0, "the example has fillings"); assert.equal(await count(), await page.evaluate(() => ["caries", "lesion"].reduce((n, k) => n + (+document.querySelector(`#count-${k}`).textContent || 0), 0)));
    const pixels = () => page.locator("#image").evaluate((c) => { const d = c.getContext("2d").getImageData(0, 0, c.width, c.height).data; let n = 0; for (let p = 0; p < d.length; p += 4) if (d[p + 2] > d[p] + 60) n++; return n; }), blue = await pixels(); assert.ok(blue > 200);
    await page.uncheck("#show-filling"); await page.waitForTimeout(100); assert.ok(await pixels() < blue / 10, "hidden fillings aren't drawn"); await page.check("#show-filling");
    await page.uncheck("#show-caries"); assert.equal(await page.locator("#findings button b", { hasText: "cavity" }).count(), 0); await page.check("#show-caries");
    await page.keyboard.press("h"); await page.waitForTimeout(100); assert.equal(await pixels(), 0, "H shows the bare X-ray"); assert.equal(await count(), usual, "the list stays"); await page.keyboard.press("h"); assert.ok(await pixels() > blue / 2);
    // Odd shapes: a wide crop of a small film and a square cut of a panoramic, which the page asks about, and a close-up, which it reads at the size of its teeth.
    const cuts = await page.evaluate(async () => { const cut = async (url, share, w, h) => { const image = await createImageBitmap(await (await fetch(url)).blob()), [x, y, a, b] = share.map((v, i) => v * (i % 2 ? image.height : image.width)), canvas = new OffscreenCanvas(w, h); canvas.getContext("2d").drawImage(image, x, y, a, b, 0, 0, w, h); return Array.from(new Uint8Array(await (await canvas.convertToBlob({ type: "image/jpeg", quality: 0.9 })).arrayBuffer())); }; return [await cut("./example.png", [0.02, 0.3, 0.96, 0.68], 2971, 1660), await cut("./example-panoramic.jpg", [0.2, 0.1, 0.55, 0.9], 1500, 1400), await cut("./example.png", [0.3, 0.25, 0.45, 0.5], 900, 780)]; });
    await page.locator("#file").setInputFiles(cuts.map((b, i) => ({ name: `cut${i}.jpg`, mimeType: "image/jpeg", buffer: Buffer.from(b) }))); await page.waitForFunction(() => xray.films.length === 6 && xray.films.every((f) => f.found || f.failed || f.ask), null, { timeout: 600000 });
    assert.deepEqual(await page.evaluate(() => xray.films.slice(3).map((f) => !!f.ask)), [true, true, false]);
    for (const [i, kind] of [[3, "bitewing"], [4, "panoramic"]]) { await page.evaluate((i) => xray.films[i].tab.click(), i); assert.ok(await page.locator("#ask").isVisible() && !(await page.locator("#results").isVisible()), "nothing is shown before the answer"); if (i === 4) await shot("3-which-kind"); await page.click(`[data-read-as=${kind}]`); await page.waitForFunction((i) => xray.films[i].found, i, { timeout: 600000 }); assert.ok(await page.locator("#results").isVisible() && await page.locator("#ask").isHidden()); }
    assert.deepEqual(await page.evaluate(() => xray.films.slice(3).map((f) => f.plan.panoramic)), [false, true, false]); assert.ok(await page.evaluate(() => xray.films[4].teeth.length > 10 && xray.films[3].found.some((f) => f.kind === "filling")), "both are read properly then");
    const films = await page.evaluate(() => { const { width, height, plan } = xray.films[5]; return plan.factor * Math.max(width, height) / 1400; }); assert.ok(films > 0.33 && films < 0.62, `a close-up of 45% of the film is read as ${films} of one`); await page.evaluate(() => { for (const f of xray.films.splice(3)) f.tab.remove(); xray.films[2].tab.click(); });
    // Some clinics export panoramics with wide black margins. Teeth are read at the same size in them.
    const framed = await page.evaluate(async () => { const image = await createImageBitmap(await (await fetch("./example-panoramic.jpg")).blob()), w = image.width, h = image.height, canvas = new OffscreenCanvas(Math.round(w * 1.5), Math.round(h * 1.5)), g = canvas.getContext("2d"); g.fillRect(0, 0, canvas.width, canvas.height); g.drawImage(image, w * 0.25, h * 0.25); return Array.from(new Uint8Array(await (await canvas.convertToBlob({ type: "image/jpeg", quality: 0.95 })).arrayBuffer())); });
    await page.locator("#file").setInputFiles({ name: "framed.jpg", mimeType: "image/jpeg", buffer: Buffer.from(framed) }); await page.waitForFunction(() => xray.films.length === 4 && xray.films[3].found, null, { timeout: 600000 });
    const both = await page.evaluate(() => [xray.films[0], xray.films[3]].map((f) => ({ ids: f.teeth.map((t) => t.id), size: f.plan.factor * (f.inner[2] - f.inner[0]), teeth: f.hasTeeth }))); assert.ok(both.every((f) => f.teeth && Math.abs(f.size / both[0].size - 1) < 0.02), JSON.stringify(both)); assert.ok(both[1].ids.filter((n) => both[0].ids.includes(n)).length >= both[0].ids.length - 1, "the same teeth get the same numbers");
    await page.evaluate(() => { xray.films.pop().tab.remove(); xray.films[2].tab.click(); });
    // The same picture as a DICOM file.
    const film = await page.evaluate(() => { const { width, height, image } = xray.current; return { width, height, gray: Array.from(image.subarray(0, width * height)) }; });
    await page.locator("#file").setInputFiles({ name: "film.dcm", mimeType: "application/dicom", buffer: dicom({ ...film, gray: film.gray.map((v) => (255 - v) * 16), stored: 12, modality: "IO", inverted: true }) }); await page.waitForFunction(() => xray.films.length === 4 && xray.films[3].found, null, { timeout: 600000 });
    assert.equal(await page.evaluate(() => xray.films[3].plan.panoramic), false); await page.evaluate(() => xray.films[3].tab.click()); assert.ok(Math.abs(await count() - usual) <= 1, "the DICOM copy reads the same"); await open("Example bitewing");
    await page.check("#show-teeth"); await page.check("#invert"); await page.waitForTimeout(300); await shot("4-teeth-inverted"); await page.uncheck("#invert"); await page.uncheck("#show-teeth");
    fs.writeFileSync(path.join(output, "bad.png"), "not an image"); await page.locator("#file").setInputFiles(path.join(output, "bad.png")); await page.waitForFunction(() => /isn't an image/.test(document.querySelector("#status").textContent)); assert.ok(await page.evaluate(() => !!xray.current.found), "a bad file leaves the open X-ray alone");
    if (folder) {
      const files = fs.readdirSync(folder).filter((f) => /\.(tiff?|png|jpe?g)$/i.test(f)).map((f) => path.join(folder, f)); await page.reload(); await page.waitForTimeout(500); const start = Date.now(); await page.locator("#file").setInputFiles(files);
      await page.waitForFunction((n) => xray.films.length === n && xray.films.every((f) => f.found || f.failed || f.ask), files.length, { timeout: 1800000 }); results.folder_ms = Date.now() - start;
      results.folder = await page.evaluate(() => xray.films.map((f) => [f.name, f.found?.map((x) => +x.peak.toFixed(2)).slice(0, 8)]));
      for (let i = 0; i < files.length; i++) { await page.evaluate((n) => xray.films[n].tab.click(), i); await page.waitForTimeout(250); await shot(`own-${i}`); }
    }
    await page.setViewportSize({ width: 390, height: 844 }); await page.waitForTimeout(500); await page.screenshot({ path: path.join(output, "5-phone.png"), fullPage: true }); assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth) <= 1, "no sideways scrolling");
    assert.deepEqual(external, [], "nothing may leave this computer"); assert.deepEqual(errors, []); results.passed = true;
  } finally { console.log(JSON.stringify(results, null, 1)); if (errors.length) console.log(errors.slice(0, 4)); await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

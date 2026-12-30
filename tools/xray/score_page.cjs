// Runs the ACTA test films through the real page and saves its maps for evaluate.py acta --maps.
// node tools/xray/score_page.cjs <acta dir> <maps dir>
const fs = require("node:fs"), path = require("node:path");
const { serve, launch } = require("../browser.cjs");
(async () => {
  const [acta, output] = process.argv.slice(2), films = path.join(acta, "1_Bitewings"), files = fs.readdirSync(films).filter((f) => /\.tif$/i.test(f)).sort(); fs.mkdirSync(output, { recursive: true });
  const server = await serve(), browser = await launch();
  try {
    const page = await browser.newPage(); await page.goto(`${server.url}/xray/?debug`); await page.waitForFunction(() => self.crossOriginIsolated, null, { timeout: 20000 });
    await page.locator("#file").setInputFiles(files.map((f) => path.join(films, f))); await page.waitForFunction((n) => xray.films.length === n && xray.films.every((f) => f.found || f.failed), files.length, { timeout: 1200000 });
    for (let i = 0; i < files.length; i++) { const map = await page.evaluate((n) => { const bytes = xray.films[n].maps.caries; let text = ""; for (let p = 0; p < bytes.length; p += 8192) text += String.fromCharCode(...bytes.subarray(p, p + 8192)); return btoa(text); }, i); fs.writeFileSync(path.join(output, `${files[i]}.u8`), Buffer.from(map, "base64")); }
    console.log(files.length, "films scored by the page");
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

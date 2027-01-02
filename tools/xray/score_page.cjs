// Runs films through the real page and saves every mark it would draw, for evaluate.py page. When the page asks which
// kind of X-ray a film is, it gets the right answer.
// node tools/xray/score_page.cjs <marks dir>: reads <set>.txt from evaluate.py files, writes <set>/<number>.json
const fs = require("node:fs"), path = require("node:path");
const { serve, launch } = require("../browser.cjs");
(async () => {
  const [folder, ...only] = process.argv.slice(2), server = await serve(), browser = await launch();
  try {
    const page = await browser.newPage();
    for (const list of fs.readdirSync(folder).filter((f) => f.endsWith(".txt") && (!only.length || only.includes(f.slice(0, -4))))) {
      const files = fs.readFileSync(path.join(folder, list), "utf8").split("\n").filter(Boolean).map((line) => line.split("\t")), out = path.join(folder, list.slice(0, -4)); fs.rmSync(out, { recursive: true, force: true }); fs.mkdirSync(out); let failed = 0, wide = 0, asked = 0, wrong = 0;
      for (let at = 0; at < files.length; at += 20) { // a few at a time: the page keeps every film's maps
        const some = files.slice(at, at + 20); await page.goto(`${server.url}/xray/?debug`); await page.waitForFunction(() => self.crossOriginIsolated && self.xray, null, { timeout: 20000 });
        const read = (n) => page.waitForFunction((n) => xray.films.length === n && xray.films.every((f) => f.found || f.failed || f.ask), n, { timeout: 1200000 });
        await page.locator("#file").setInputFiles(some.map(([file]) => file)); await read(some.length);
        for (const i of await page.evaluate(() => xray.films.flatMap((f, i) => f.ask ? [i] : []))) { asked++; await page.evaluate((i) => xray.films[i].tab.click(), i); await page.click(`[data-read-as="${some[i][1] === "panoramic" ? "panoramic" : "bitewing"}"]`); await read(some.length); }
        const films = await page.evaluate(() => xray.films.map((f) => ({ panoramic: f.plan?.panoramic, marks: f.found?.map(({ kind, peak, size, box, curves, teeth }) => ({ kind, peak, size, box, curves, teeth })), teeth: f.teeth })));
        films.forEach((film, i) => { if (!film.marks) failed++; if (film.panoramic) wide++; if (some[i][1] && film.panoramic !== (some[i][1] === "panoramic")) wrong++; fs.writeFileSync(path.join(out, `${at + i}.json`), JSON.stringify({ marks: [], ...film })); });
      }
      console.log(list.slice(0, -4), files.length, "films,", wide, "read as panoramics,", asked, "asked about,", wrong, "read as the wrong kind,", failed, "failed");
    }
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

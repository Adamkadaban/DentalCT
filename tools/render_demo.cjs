// Makes the landing page and README pictures by driving the real app on an openly licensed scan.
// node tools/render_demo.cjs <scan file> <output dir>
const fs = require("node:fs"), path = require("node:path");
const { serve, launch } = require("./browser.cjs");

(async () => {
  const [file, output] = process.argv.slice(2);
  fs.mkdirSync(output, { recursive: true });
  const server = await serve(), browser = await launch();
  try {
    const page = await (await browser.newContext({ viewport: { width: 1600, height: 1000 }, serviceWorkers: "block", bypassCSP: true })).newPage();
    page.on("pageerror", (e) => console.error(e.message));
    await page.goto(`${server.url}/?debug`);
    await page.locator("#file").setInputFiles(file); await page.waitForFunction(() => dentalct.volume, null, { timeout: 240000 });
    await page.waitForFunction(() => ["done", "ask", "error"].includes(dentalct.finder?.phase), null, { timeout: 600000 });
    if (await page.evaluate(() => dentalct.finder.phase === "ask")) { await page.click("#finder-action"); await page.waitForFunction(() => dentalct.finder.phase === "done", null, { timeout: 3600000 }); }
    console.log(await page.evaluate(() => ({ teeth: dentalct.anatomy.teeth.map((t) => t.universal), warning: dentalct.anatomy.warning })));
    const settle = async () => { await page.waitForTimeout(700); await page.waitForFunction(() => dentalct.view.settled, null, { timeout: 60000 }); };
    const turn = (x, y) => page.evaluate(([x, y]) => { // camera from the front, turned by x and tipped by y (radians)
      const right = [Math.cos(x), Math.sin(x), 0], back = [Math.sin(x) * Math.cos(y), -Math.cos(x) * Math.cos(y), Math.sin(y)];
      const up = [back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2], back[0] * right[1] - back[1] * right[0]];
      dentalct.view.state.M = [...right, ...up, ...back]; dentalct.view.draw();
    }, [x, y]);
    const shot = (name, locator = page) => locator.screenshot({ path: path.join(output, `${name}.png`) });

    await page.click("[data-look=teeth]"); await settle(); await shot("app");
    await page.addStyleTag({ content: ".overlay,.orientation-gizmo,.enlarge{display:none!important}#workspace{grid-template-columns:1fr 0!important}#review{grid-template-columns:1fr 0!important;gap:0!important}" });
    await page.setViewportSize({ width: 1200, height: 1048 }); await page.waitForTimeout(500);
    for (const look of ["bone", "teeth", "pulp"]) {
      await page.click(`[data-look=${look}]`, { force: true }).catch(() => page.evaluate((l) => document.querySelector(`[data-look=${l}]`).click(), look));
      await page.evaluate(() => dentalct.view.fit()); await page.waitForTimeout(600); await turn(-0.6, 0.16); await page.evaluate(() => { dentalct.view.state.dist *= 0.86; dentalct.view.draw(); }); await settle();
      await shot(`hero-${look}`, page.locator("#volume-canvas"));
    }
  } finally { await browser.close(); server.close(); }
})().catch((error) => { console.error(error); process.exit(1); });

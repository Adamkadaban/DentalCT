const { chromium } = require("playwright");
const fs = require("node:fs");
const path = require("node:path");

async function main() {
  const out = process.argv[2] || "profile-results";
  fs.mkdirSync(out, { recursive: true });
  const browser = await chromium.launch({ headless: true, args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--disable-dev-shm-usage"] });
  try {
    const page = await browser.newPage({ viewport: { width: 1100, height: 900 } });
    await page.addInitScript(() => {
      window.frameSamples = [];
      window.profileFrames = false;
      let context, draws = 0;
      const get = HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext = function(type, ...args) {
        const value = get.call(this, type, ...args);
        if (type === "webgl2") context = value;
        return value;
      };
      for (const name of ["drawElements", "drawArrays"]) {
        const original = WebGL2RenderingContext.prototype[name];
        WebGL2RenderingContext.prototype[name] = function(...args) { draws++; return original.apply(this, args); };
      }
      const raf = requestAnimationFrame;
      window.requestAnimationFrame = (callback) => raf((time) => {
        const before = draws, start = performance.now();
        callback(time);
        if (window.profileFrames && draws !== before && context) {
          context.finish();
          window.frameSamples.push(performance.now() - start);
        }
      });
    });
    await page.goto("http://127.0.0.1:8001/");
    await page.selectOption("#dataset", "posterior/manifest.json");
    await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("7 completed"));
    const methods = await page.locator("#method option").evaluateAll((options) => options.map((o) => ({ id: o.value, name: o.textContent })));
    const results = [];
    for (const method of methods) {
      const start = Date.now();
      await page.selectOption("#method", method.id);
      await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("7 completed"));
      await page.evaluate(() => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))));
      const loadMs = Date.now() - start;
      await page.locator("#reset").click();
      await page.locator("#scene").screenshot({ path: path.join(out, `${method.id}.png`) });
      await page.evaluate(() => { window.frameSamples = []; window.profileFrames = true; });
      const box = await page.locator("#surface").boundingBox();
      await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
      await page.mouse.down();
      for (let i = 1; i <= 8; i++) {
        await page.mouse.move(box.x + box.width / 2 + i * 5, box.y + box.height / 2 + i);
        await page.evaluate(() => new Promise(requestAnimationFrame));
      }
      await page.mouse.up();
      const frames = await page.evaluate(() => { window.profileFrames = false; return window.frameSamples; });
      frames.sort((a, b) => a - b);
      if (frames.length < 3) throw new Error("Too few completed render samples");
      results.push({ ...method, method_switch_ready_ms: loadMs, software_gl_frame_median_ms: frames[Math.floor(frames.length / 2)], frames: frames.length, flags: await page.locator("#method-warnings").innerText() });
    }
    await page.goto("http://127.0.0.1:8001/?tooth=31");
    await page.waitForFunction(() => document.querySelector("#status").textContent.startsWith("2 completed"));
    for (const method of ["learned", "refined"]) {
      await page.locator(`[data-boundary="${method}"]`).click();
      await page.waitForLoadState("networkidle");
      await page.locator("#scene").screenshot({ path: path.join(out, `detail-${method}.png`) });
    }
    fs.writeFileSync(path.join(out, "lab-profile.json"), JSON.stringify({
      environment: "Azure Standard_B4ms, Chromium SwiftShader CPU rendering; not a laptop/GPU FPS claim",
      methods: results,
    }, null, 2));
    console.log(JSON.stringify(results, null, 2));
  } finally { await browser.close(); }
}
main().catch((error) => { console.error(error); process.exitCode = 1; });

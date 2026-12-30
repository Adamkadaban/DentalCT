// Requires generated private detail assets and the local lab server.
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const url = process.env.DENTALCT_TEST_URL || "http://127.0.0.1:8001";
const artifacts = process.env.DENTALCT_TEST_ARTIFACTS;

async function main() {
  const executable = process.env.CHROME_BIN || "/usr/bin/google-chrome";
  const browser = await chromium.launch({
    ...(fs.existsSync(executable) ? { executablePath: executable } : {}),
    headless: true,
    args: ["--disable-dev-shm-usage", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1100 } });
    const errors = [], external = [];
    page.on("pageerror", (error) => errors.push(error.message));
    page.on("request", (request) => {
      if (new URL(request.url()).origin !== new URL(url).origin) external.push(request.url());
    });
    const ready = async (detail) => {
      await page.waitForFunction((wanted) => {
        const status = document.querySelector("#status")?.textContent || "";
        return status.includes("completed") && !document.querySelector("#dataset").disabled
          && document.body.classList.contains("native-detail") === wanted;
      }, detail);
      await page.waitForLoadState("networkidle");
    };
    const range = (id, value) => page.locator(`#${id}`).evaluate((element, next) => {
      element.value = String(next);
      element.dispatchEvent(new Event("input", { bubbles: true }));
    }, value);
    const pixelHash = () => page.locator("#axial-canvas").evaluate((canvas) => {
      const pixels = canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data;
      let hash = 2166136261;
      for (const byte of pixels) hash = Math.imul(hash ^ byte, 16777619) >>> 0;
      return hash;
    });
    const viewValues = () => page.evaluate(() => ({
      selected: document.querySelector("#candidate").value,
      method: document.querySelector("#method").value,
      axial: document.querySelector("#axial").value,
      bone: document.querySelector("#bone-opacity").value,
      shell: document.querySelector("#tooth-opacity").value,
      clip: document.querySelector("#clip").value,
      pulp: document.querySelector("#pulp-source").value,
    }));

    await page.goto(url);
    await ready(false);
    await page.locator("#candidate").selectOption({ label: "Predicted #31 (FDI 47)" });
    await range("axial", 75);
    await range("bone-opacity", 8);
    await range("tooth-opacity", 55);
    await range("clip", 85);
    const overview = await viewValues();
    await page.locator("#open-detail").click();
    await ready(true);
    assert.match(await page.locator("#source-badge").innerText(), /0\.15 mm original/);
    assert.equal(await page.locator("#detail-tooth").inputValue(), "31");
    assert.equal(await page.locator("#pulp-source").inputValue(), "tapseg");
    assert.match(await page.locator("#prediction-badge").innerText(), /0\.30/);
    assert.equal(await page.locator(".pulp-swatch").evaluate((e) => getComputedStyle(e).backgroundColor), "rgb(239, 143, 154)");
    assert.equal(await page.locator(".canal-swatch").evaluate((e) => getComputedStyle(e).backgroundColor), "rgb(156, 219, 146)");

    await page.locator('[data-boundary="refined"]').click();
    await ready(true);
    await range("axial", 110);
    await range("tooth-opacity", 38);
    const detail = await viewValues();
    await page.locator("#detail-next").click();
    await page.waitForFunction(() => document.querySelector("#detail-tooth").value === "32");
    await ready(true);
    await page.goBack();
    await page.waitForFunction(() => document.querySelector("#detail-tooth").value === "31");
    await ready(true);
    assert.deepEqual(await viewValues(), detail, "Browser Back must restore detail controls and slices");
    await page.locator("#detail-back").click();
    await ready(false);
    assert.deepEqual(await viewValues(), overview, "Full-scan return must restore the original inspection state");
    assert.equal(new URL(page.url()).searchParams.has("tooth"), false);
    await page.locator("#open-detail").click();
    await ready(true);

    const planes = await page.evaluate(async () => {
      const base = "/experiments/details/tooth-31/";
      const manifest = await (await fetch(base + "manifest.json")).json();
      const arrays = await Promise.all([
        manifest.anatomy.labels, manifest.anatomy.alternatives[0].labels,
        manifest.methods[0].labels, manifest.methods[1].labels,
      ].map(async (name) => new Uint8Array(await (await fetch(base + name)).arrayBuffer())));
      const id = manifest.candidates[0].id, area = manifest.shape[1] * manifest.shape[2];
      const pulpDifference = arrays[0].findIndex((value, i) => (value === id) !== (arrays[1][i] === id));
      const canal = arrays[0].findIndex((value) => value === 240 || value === 241);
      const edgeDifference = arrays[2].findIndex((value, i) => value !== arrays[3][i]);
      return { pulp: Math.floor(pulpDifference / area), canal: Math.floor(canal / area), edge: Math.floor(edgeDifference / area) };
    });
    assert.ok(Object.values(planes).every((index) => index >= 0));
    await range("axial", planes.pulp);
    await page.locator("#pulp-source").selectOption("base");
    const baselinePulp = await pixelHash();
    await page.locator("#pulp-source").selectOption("tapseg");
    assert.notEqual(await pixelHash(), baselinePulp, "Independent pulp labels must change the displayed overlay");
    await range("axial", planes.canal);
    await page.locator("#show-canals").check();
    const withCanal = await pixelHash();
    await page.locator("#show-canals").uncheck();
    assert.notEqual(await pixelHash(), withCanal, "Canal toggle must change the source overlay");
    await page.locator("#show-canals").check();
    await range("axial", planes.edge);
    await page.locator('[data-boundary="learned"]').click();
    await ready(true);
    const originalEdge = await pixelHash();
    await page.locator('[data-boundary="refined"]').click();
    await ready(true);
    assert.notEqual(await pixelHash(), originalEdge, "Refinement must change the boundary overlay");

    await range("axial", 110);
    await page.locator("#intensity-preview summary").click();
    await page.locator("#intensity-mode").check();
    await range("intensity-threshold", 0);
    const high = await pixelHash();
    await range("intensity-threshold", 4000);
    assert.notEqual(await pixelHash(), high);
    await page.locator("#overlay").uncheck();
    assert.equal(await page.locator("#intensity-mode").isDisabled(), true);
    assert.match(await page.locator("#anatomy-note").innerText(), /Slice overlays are off/);
    await page.locator("#overlay").check();
    await page.locator("#intensity-mode").uncheck();

    const x = +(await page.locator("#sagittal").inputValue());
    await page.locator("#axial-canvas").focus();
    await page.keyboard.press("ArrowRight");
    assert.equal(+(await page.locator("#sagittal").inputValue()), x + 1);
    assert.match(await page.locator("#crosshair-position").innerText(), /Linked voxel/);
    assert.match(await page.locator("#axial").getAttribute("aria-valuetext"), /Slice 111 of 191/);
    await page.locator("#detail-tooth").selectOption("1");
    await page.waitForFunction(() => document.querySelector("#detail-tooth").value === "1");
    await ready(true);
    await page.locator("#pulp-source").selectOption("base");
    assert.match(await page.locator("#pulp-state").innerText(), /No pulp prediction/);
    await page.locator("#detail-tooth").selectOption("31");
    await page.waitForFunction(() => document.querySelector("#detail-tooth").value === "31");
    await ready(true);
    await page.locator('[data-boundary="refined"]').click();
    await ready(true);
    if (artifacts) {
      await page.evaluate(() => scrollTo(0, 0));
      await page.screenshot({ path: path.join(artifacts, "native-ui-final.png") });
    }
    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForFunction(() => document.querySelector("#anatomy-controls").parentElement.classList.contains("scene-column"));
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);
    assert.ok(await page.locator("#axial").evaluate((e) => e.getBoundingClientRect().height >= 44));
    assert.ok(await page.locator("#scene").evaluate((e) => e.getBoundingClientRect().top < 700));
    if (artifacts) await page.screenshot({ path: path.join(artifacts, "mobile-ui-final.png") });
    assert.deepEqual(errors, []);
    assert.deepEqual(external, []);
    console.log("Native navigation/history, independent layers, refinement, intensity preview, linked keyboard slices, missing-pulp state, mobile layout and local-only requests passed.");
  } finally {
    await browser.close();
  }
}

main().catch((error) => { console.error(error); process.exitCode = 1; });

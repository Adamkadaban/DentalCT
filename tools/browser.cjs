// Shared launcher for the browser checks. Uses installed Chrome with the real GPU when present.
const fs = require("node:fs"), http = require("node:http"), path = require("node:path");
const { chromium } = require("playwright");
const TYPES = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".wasm": "application/wasm" };

// Serves web/ on a free local port. extra: { "/path": file } outside web/.
exports.serve = (extra = {}) => new Promise((resolve) => {
  const root = path.join(__dirname, "..", "web");
  const server = http.createServer((request, response) => {
    const name = new URL(request.url, "http://x").pathname, file = extra[name] || path.join(root, decodeURIComponent(name).replace(/\/$/, "/index.html"));
    if ((!extra[name] && !file.startsWith(root)) || !fs.existsSync(file)) { response.writeHead(404).end(); return; }
    response.writeHead(200, { "Content-Type": TYPES[path.extname(file)] || "application/octet-stream" }); fs.createReadStream(file).pipe(response);
  }).listen(0, "127.0.0.1", () => resolve({ url: `http://127.0.0.1:${server.address().port}`, close: () => server.close() }));
});
exports.launch = (options = {}) => {
  const chrome = ["/usr/bin/google-chrome", "/usr/bin/chromium"].find((p) => fs.existsSync(p));
  return chromium.launch({ headless: true, executablePath: process.env.CHROME || chrome, args: ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-angle=vulkan", "--ignore-gpu-blocklist", "--disable-vulkan-surface"], ...options });
};

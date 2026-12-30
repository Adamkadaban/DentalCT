// One 2D image pane: draws a source image at screen resolution with vector overlays on top, and
// handles pan, zoom, brightness/contrast and the ruler. Coordinates passed in and out are image pixels.
const INK = "rgba(232,238,242,.85)";

export class View2D {
  // options: point(u, v, event, phase) for left clicks/drags, step(delta) for the wheel, level(dx, dy),
  // overlay(context, view), contextKey() naming the current cut (rulers belong to one cut),
  // mm(): [horizontal, vertical] millimetres per image pixel, tool(): "ruler" | "".
  // zoomOnWheel, panOnDrag: for single images, where there is nothing to scroll through.
  constructor(canvas, options) {
    Object.assign(this, { canvas, options, image: null, zoom: 1, center: null, rulers: [], active: null });
    new ResizeObserver(() => this.draw()).observe(canvas);
    this.bind();
  }
  setImage(image) { this.image = image; }
  get size() { return [this.canvas.clientWidth, this.canvas.clientHeight]; }
  // Screen pixels per image pixel; mm aspect keeps anisotropic voxels in proportion.
  get scale() {
    const [w, h] = this.size, [mx, my] = this.options.mm();
    const fit = Math.min(w / (this.image.width * mx), h / (this.image.height * my)) * this.zoom;
    return [fit * mx, fit * my];
  }
  toScreen(u, v) { const [w, h] = this.size, [sx, sy] = this.scale, [cx, cy] = this.center || [this.image.width / 2, this.image.height / 2]; return [w / 2 + (u - cx) * sx, h / 2 + (v - cy) * sy]; }
  toImage(x, y) { const [w, h] = this.size, [sx, sy] = this.scale, [cx, cy] = this.center || [this.image.width / 2, this.image.height / 2]; return [cx + (x - w / 2) / sx, cy + (y - h / 2) / sy]; }
  fit() { this.zoom = 1; this.center = null; }
  // Frames a box given in image pixels.
  frame([u0, v0, u1, v1], limit = 6) {
    const { width, height } = this.image, [mx, my] = this.options.mm(), [w, h] = this.size;
    if (!w || !h) return;
    const base = Math.min(w / (width * mx), h / (height * my));
    this.zoom = Math.max(1, Math.min(limit, Math.min(w / ((u1 - u0) * mx), h / ((v1 - v0) * my)) / base));
    this.center = [(u0 + u1) / 2, (v0 + v1) / 2];
  }
  draw() {
    const [w, h] = this.size, ratio = Math.min(devicePixelRatio || 1, 2);
    if (!w || !h) return;
    const W = Math.round(w * ratio), H = Math.round(h * ratio), context = this.canvas.getContext("2d");
    if (this.canvas.width !== W || this.canvas.height !== H) { this.canvas.width = W; this.canvas.height = H; }
    context.setTransform(ratio, 0, 0, ratio, 0, 0); context.fillStyle = "#000"; context.fillRect(0, 0, w, h);
    if (!this.image) return;
    const [sx, sy] = this.scale, [x, y] = this.toScreen(0, 0);
    context.imageSmoothingEnabled = true; context.imageSmoothingQuality = "high";
    context.drawImage(this.image, x, y, this.image.width * sx, this.image.height * sy);
    this.options.overlay?.(context, this);
    this.drawRulers(context); this.options.drawn?.(this);
  }
  // Runs paint with the context mapped to image pixels; line widths divide by the returned scale.
  inImageSpace(context, paint) {
    const [sx, sy] = this.scale, [x, y] = this.toScreen(0, 0);
    context.save(); context.translate(x, y); context.scale(sx, sy); paint(1 / Math.sqrt(sx * sy)); context.restore();
  }
  text(context, value, x, y, { align = "left", baseline = "middle", color = INK, font = "500 11px system-ui, sans-serif" } = {}) {
    context.font = font; context.textAlign = align; context.textBaseline = baseline; context.lineWidth = 3; context.lineJoin = "round";
    // Labels stay inside the picture, whatever they belong to.
    const [w, h] = this.size, wide = context.measureText(value).width, left = align === "center" ? wide / 2 : align === "right" ? wide : 0; x = Math.max(left + 4, Math.min(w - 4 - wide + left, x)); y = Math.max(10, Math.min(h - 10, y));
    context.strokeStyle = "rgba(0,0,0,.75)"; context.strokeText(value, x, y); context.fillStyle = color; context.fillText(value, x, y);
  }
  scaleBar(context, { x = 12, bottom = 14 } = {}) {
    const [, h] = this.size, perMm = this.scale[0] / this.options.mm()[0], length = [1, 2, 5, 10, 20, 50].find((mm) => mm * perMm >= 42) || 50, y = h - bottom;
    context.strokeStyle = INK; context.lineWidth = 1; context.beginPath();
    context.moveTo(x + 0.5, y - 4); context.lineTo(x + 0.5, y + 0.5); context.lineTo(x + length * perMm, y + 0.5); context.lineTo(x + length * perMm, y - 4); context.stroke();
    this.text(context, `${length} mm`, x + length * perMm + 6, y - 2);
  }
  length([a, b]) { const [mx, my] = this.options.mm(); return Math.hypot((a[0] - b[0]) * mx, (a[1] - b[1]) * my); }
  drawRulers(context) {
    const key = this.options.contextKey();
    for (const ruler of this.rulers) {
      if (ruler.key !== key) continue;
      const [a, b] = ruler.points.map((p) => this.toScreen(...p));
      for (const [width, color] of [[3.5, "rgba(0,0,0,.7)"], [1.5, "#ffe08a"]]) {
        context.strokeStyle = color; context.lineWidth = width; context.beginPath(); context.moveTo(...a); context.lineTo(...b);
        const angle = Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2, dx = Math.cos(angle) * 5, dy = Math.sin(angle) * 5;
        for (const p of [a, b]) { context.moveTo(p[0] - dx, p[1] - dy); context.lineTo(p[0] + dx, p[1] + dy); }
        context.stroke();
      }
      this.text(context, `${this.length(ruler.points).toFixed(1)} mm`, (a[0] + b[0]) / 2 + 8, (a[1] + b[1]) / 2 - 10, { color: "#ffe08a", font: "600 12px system-ui, sans-serif" });
    }
  }
  clearRulers() { this.rulers = []; this.draw(); }
  bind() {
    const { canvas, options } = this;
    const at = (event) => { const rect = canvas.getBoundingClientRect(); return this.toImage(event.clientX - rect.left, event.clientY - rect.top); };
    const inside = ([u, v]) => u >= 0 && v >= 0 && u < this.image.width && v < this.image.height;
    const clampPoint = ([u, v]) => [Math.max(0, Math.min(this.image.width - 0.01, u)), Math.max(0, Math.min(this.image.height - 0.01, v))];
    let drag = null, pinch = null;
    const fingers = new Map(), spread = () => { const [a, b] = [...fingers.values()]; return { d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, x: (a[0] + b[0]) / 2, y: (a[1] + b[1]) / 2 }; };
    canvas.addEventListener("contextmenu", (event) => event.preventDefault());
    canvas.addEventListener("pointerdown", (event) => {
      if (!this.image) return;
      if (event.pointerType === "touch") {
        fingers.set(event.pointerId, [event.clientX, event.clientY]);
        if (fingers.size === 2) { if (drag?.kind === "ruler") this.rulers.pop(); drag = null; pinch = spread(); return; }
      }
      const p = at(event), kind = event.button === 1 || (options.panOnDrag && event.button === 0) || (event.button === 0 && event.shiftKey) ? "pan" : event.button === 2 ? "level" : options.tool?.() === "ruler" ? "ruler" : "point";
      if ((kind === "ruler" || kind === "point") && !inside(p)) return;
      canvas.setPointerCapture(event.pointerId); drag = { kind, x: event.clientX, y: event.clientY, p, moved: false };
      if (kind === "ruler") { this.active = { key: options.contextKey(), points: [p, p] }; this.rulers.push(this.active); }
      if (kind === "point") options.point?.(...p, event, "down");
      if (kind === "pan") event.preventDefault();
    });
    canvas.addEventListener("pointermove", (event) => {
      if (fingers.has(event.pointerId)) fingers.set(event.pointerId, [event.clientX, event.clientY]);
      if (pinch) { // two fingers zoom and move the image together
        if (fingers.size < 2) return;
        const next = spread(), rect = canvas.getBoundingClientRect(), under = this.toImage(pinch.x - rect.left, pinch.y - rect.top);
        this.zoom = Math.max(1, Math.min(12, this.zoom * next.d / pinch.d)); this.center ||= [this.image.width / 2, this.image.height / 2];
        const now = this.toImage(next.x - rect.left, next.y - rect.top); this.center = [this.center[0] + under[0] - now[0], this.center[1] + under[1] - now[1]];
        pinch = next; this.draw(); return;
      }
      if (!drag) { options.hover?.(this.image && inside(at(event)) ? at(event) : null, event); return; }
      const dx = event.clientX - drag.x, dy = event.clientY - drag.y;
      if (!drag.moved && Math.hypot(dx, dy) < 3) return;
      drag.moved = true;
      if (drag.kind === "ruler") { this.active.points[1] = clampPoint(at(event)); this.draw(); }
      if (drag.kind === "point") options.point?.(...clampPoint(at(event)), event, "move");
      if (drag.kind === "level") { options.level?.(dx, dy); drag.x = event.clientX; drag.y = event.clientY; }
      if (drag.kind === "pan") {
        const [sx, sy] = this.scale, c = this.center || [this.image.width / 2, this.image.height / 2];
        this.center = [c[0] - dx / sx, c[1] - dy / sy]; drag.x = event.clientX; drag.y = event.clientY; this.draw();
      }
    });
    const end = (event) => {
      fingers.delete(event.pointerId); if (!fingers.size) pinch = null;
      if (!drag) return;
      if (drag.kind === "ruler") { if (this.length(this.active.points) < 0.3) this.rulers.pop(); this.active = null; this.draw(); options.measured?.(); }
      if ((drag.kind === "point" || (options.panOnDrag && drag.kind === "pan" && !drag.moved)) && event.type === "pointerup") options.point?.(...clampPoint(at(event)), event, drag.moved ? "end" : "click");
      drag = null;
    };
    canvas.addEventListener("pointerup", end); canvas.addEventListener("pointercancel", end);
    canvas.addEventListener("pointerleave", (event) => { if (!drag) options.hover?.(null, event); });
    canvas.addEventListener("dblclick", (event) => { if (this.image && inside(at(event))) options.double?.(...at(event)); });
    let wheel = 0;
    canvas.addEventListener("wheel", (event) => {
      if (!this.image) return;
      event.preventDefault();
      if (event.ctrlKey || event.metaKey || options.zoomOnWheel) {
        const before = at(event); this.zoom = Math.max(1, Math.min(12, this.zoom * Math.exp(-event.deltaY * 0.003)));
        if (this.zoom === 1) this.center = null;
        else { const after = at(event), c = this.center || [this.image.width / 2, this.image.height / 2]; this.center = [c[0] + before[0] - after[0], c[1] + before[1] - after[1]]; }
        this.draw(); return;
      }
      // Trackpads send many small deltas; step once per ~30 px so slices don't race.
      wheel += event.deltaMode ? Math.sign(event.deltaY) * 30 : event.deltaY;
      const steps = Math.trunc(wheel / 30); if (steps) { wheel -= steps * 30; options.step?.(Math.max(-4, Math.min(4, steps))); }
    }, { passive: false });
  }
}

// Closed outlines where a sampled field crosses `level`, as a Path2D in lattice coordinates
// (or any object with moveTo/lineTo/closePath) mapped by (c, r) -> [x0 + c * step, y0 + r * step]. Marching squares with linear interpolation.
export function outline(field, columns, rows, level, x0 = 0, y0 = 0, step = 1, path = new Path2D()) {
  const next = new Map(), points = new Map();
  const value = (c, r) => c < 0 || r < 0 || c >= columns || r >= rows ? 0 : field[r * columns + c];
  const width = columns + 2, key = (c, r, vertical) => ((r + 1) * width + c + 1) * 2 + vertical;
  const cross = (c, r, vertical) => {
    const k = key(c, r, vertical);
    if (!points.has(k)) {
      const a = value(c, r), b = vertical ? value(c, r + 1) : value(c + 1, r), f = (level - a) / (b - a);
      points.set(k, vertical ? [x0 + c * step, y0 + (r + f) * step] : [x0 + (c + f) * step, y0 + r * step]);
    }
    return k;
  };
  for (let r = -1; r < rows; r++) for (let c = -1; c < columns; c++) {
    const code = (value(c, r) >= level ? 1 : 0) | (value(c + 1, r) >= level ? 2 : 0) | (value(c + 1, r + 1) >= level ? 4 : 0) | (value(c, r + 1) >= level ? 8 : 0);
    if (!code || code === 15) continue;
    const top = () => cross(c, r, 0), right = () => cross(c + 1, r, 1), bottom = () => cross(c, r + 1, 0), left = () => cross(c, r, 1);
    // Directed so the inside stays on the right; every crossing then has one outgoing edge.
    const add = (a, b) => next.set(a, b);
    switch (code) {
      case 1: add(left(), top()); break; case 2: add(top(), right()); break; case 3: add(left(), right()); break; case 4: add(right(), bottom()); break;
      case 5: add(left(), top()); add(right(), bottom()); break; case 6: add(top(), bottom()); break; case 7: add(left(), bottom()); break; case 8: add(bottom(), left()); break;
      case 9: add(bottom(), top()); break; case 10: add(top(), right()); add(bottom(), left()); break; case 11: add(bottom(), right()); break; case 12: add(right(), left()); break;
      case 13: add(right(), top()); break; case 14: add(top(), left()); break;
    }
  }
  let any = false;
  while (next.size) {
    const [start] = next.keys(); let at = start; path.moveTo(...points.get(at)); any = true;
    while (next.has(at)) { const to = next.get(at); next.delete(at); if (to !== start) path.lineTo(...points.get(to)); at = to; }
    path.closePath();
  }
  return any ? path : null;
}

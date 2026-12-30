// Tooth chart drawn from the scan itself: every tooth's own cheek-side outline, laid out in two
// rows the way a dentist faces the patient (patient's right on the left).
import { silhouette } from "./measure.mjs?v=20261230h";
import { outline } from "./view2d.mjs?v=20261230h";

const NS = "http://www.w3.org/2000/svg";
const make = (name, attributes = {}) => { const e = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v); return e; };
// SVG path data for the outlines; same tracing as the slices.
function pathData(field, columns, rows) {
  const parts = [], recorder = { moveTo: (x, y) => parts.push(`M${x.toFixed(2)} ${y.toFixed(2)}`), lineTo: (x, y) => parts.push(`L${x.toFixed(2)} ${y.toFixed(2)}`), closePath: () => parts.push("Z") };
  return outline(field, columns, rows, 127.5, 0, 0, 1, recorder) ? parts.join("") : "";
}

export function drawChart(host, anatomy, { outward, select, hover }) {
  const W = 290, gap = 2, unit = 0.5, top = 16, svg = make("svg"), nodes = new Map();
  const shapes = new Map(anatomy.teeth.map((tooth) => { const s = silhouette(tooth, outward(tooth)); return [tooth.id, { ...s, width: s.columns * unit, height: s.rows * unit }]; }));
  const rows = [Array.from({ length: 16 }, (_, i) => i + 1), Array.from({ length: 16 }, (_, i) => 32 - i)];
  const typical = [8.5, 9.5, 10, 7, 7, 7.5, 6.5, 8.5, 8.5, 6.5, 7.5, 7, 7, 10, 9.5, 8.5];
  const width = (id, i) => shapes.get(id)?.width || typical[i];
  // One scale for both rows, so sizes compare honestly; narrow teeth still get a readable cell.
  const CELL = 13;
  let scale = 2.6;
  while (scale > 1 && rows.some((row) => row.reduce((s, id, i) => s + Math.max(CELL, width(id, i) * scale), 0) > W - 8)) scale -= 0.02;
  const tall = (row) => Math.max(18, ...row.map((id) => shapes.get(id)?.height || 0)) * scale, upper = tall(rows[0]), lowerTop = top + upper + 5, bottom = lowerTop + tall(rows[1]);
  svg.setAttribute("viewBox", `0 0 ${W} ${Math.ceil(bottom + 15)}`);
  rows.forEach((row, lower) => {
    const cell = (id, i) => Math.max(CELL, width(id, i) * scale), room = row.reduce((s, id, i) => s + cell(id, i), 0), space = Math.max(0.5, Math.min(gap, (W - room) / 15));
    let left = (W - room - space * 15) / 2;
    row.forEach((id, i) => {
      const shape = shapes.get(id), w = width(id, i) * scale, x = left + (cell(id, i) - w) / 2, tooth = anatomy.tooth(id), h = (shape?.height || 18) * scale;
      const group = make("g", { class: `tooth${tooth ? "" : " missing"}` });
      // Crowns meet in the middle: upper teeth hang down to it, lower teeth stand up to it.
      const y = lower ? lowerTop : top + upper - h;
      if (tooth) {
        group.setAttribute("tabindex", "0"); group.setAttribute("role", "button"); group.setAttribute("aria-label", `Tooth ${id}, ${tooth.anatomy}`); group.setAttribute("aria-pressed", "false");
        group.append(make("rect", { x: x - 1, y: lower ? lowerTop : 0, width: w + 2, height: lower ? bottom + 15 - lowerTop : top + upper, fill: "transparent", rx: 2 }), make("path", { d: pathData(shape.field, shape.columns, shape.rows), transform: `translate(${x} ${y}) scale(${unit * scale})` }));
        group.onclick = () => select(id); group.onpointerenter = () => hover(id); group.onpointerleave = () => hover(0);
        group.onkeydown = (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(id); } };
      } else group.append(make("path", { d: `M${x + 1} ${lower ? lowerTop : top + upper - 16}h${w - 2}v16h${2 - w}z` }));
      const label = make("text", { x: x + w / 2, y: lower ? bottom + 12 : 10 }); label.textContent = id; group.append(label);
      svg.append(group); nodes.set(id, group); left += cell(id, i) + space;
    });
  });
  host.replaceChildren(svg);
  let hovered = 0, selected = 0;
  return {
    hover(id) { nodes.get(hovered)?.classList.remove("hover"); nodes.get(id)?.classList.add("hover"); hovered = id; },
    select(id) { for (const [n, on] of [[selected, false], [id, true]]) { nodes.get(n)?.classList.toggle("selected", on); nodes.get(n)?.setAttribute("aria-pressed", String(on)); } selected = id; },
  };
}

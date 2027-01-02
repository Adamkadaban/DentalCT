// Tooth chart: the same standard shapes for everybody, drawn from average tooth sizes and never from the
// scan. Two rows, the way a dentist faces the patient (patient's right on the left).
const NS = "http://www.w3.org/2000/svg";
const make = (name, attributes = {}) => { const e = document.createElementNS(NS, name); for (const [k, v] of Object.entries(attributes)) e.setAttribute(k, v); return e; };

// From the middle to the back: crown width, neck width, crown height, root length (mm), top of the crown, roots,
// and how far apart the root tips of molars are. An upper first premolar's second root stands behind the first.
const UPPER = [[8.5, 6.6, 10.5, 13, "edge", 1], [6.6, 4.9, 9, 13, "edge", 1], [7.6, 5.6, 10, 17, "point", 1], [7.1, 5, 8.5, 14, "blunt", 1.5], [6.9, 5, 8.2, 14, "blunt", 1], [10.2, 8.2, 7.6, 12.5, "cusps", 3, 1.12], [9.3, 7.5, 7.1, 11.5, "cusps", 3, .85], [8.5, 6.6, 6.5, 10.5, "cusps", 1]];
const LOWER = [[5.2, 3.7, 9, 12.5, "edge", 1], [5.7, 4.1, 9.5, 14, "edge", 1], [7, 5.4, 11, 16, "point", 1], [7, 5, 8.6, 14, "blunt", 1], [7.1, 5.2, 8.1, 14.5, "blunt", 1], [11.2, 9.2, 7.6, 14, "cusps", 2, 1.12], [10.5, 8.6, 7.1, 13, "cusps", 2, .85], [10, 8, 6.9, 10.5, "cusps", 2, .7]];
// Top of a crown from its back corner to its front corner, in half widths and crown heights.
const TOPS = {
  edge: "C-1 .1 -.9 0 -.62 0 L.78 0 C.94 0 1 .06 1 .2",
  point: "C-1 .22 -.3 .02 -.02 0 C.22 .02 1 .18 1 .34",
  blunt: "C-1 .2 -.66 .07 -.3 .02 C-.1 -.01 .12 -.01 .3 .02 C.68 .08 1 .18 1 .36",
  cusps: "C-1 .14 -.84 .03 -.56 .03 C-.3 .03 -.18 .13 -.04 .15 C.1 .13 .26 0 .54 0 C.84 0 1 .12 1 .34",
};
const START = { edge: .3, point: .4, blunt: .4, cusps: .4 };

// A right-hand tooth with its crown's top at y = 0 and its root down. Its front side is at +x.
function toothShape([width, neck, height, length, top, roots, apart = 1]) {
  const w = width / 2, n = neck / 2, at = (x, y) => `${(+x).toFixed(2)} ${(+y).toFixed(2)}`, below = (s) => height + s * length;
  const edge = TOPS[top].replace(/(-?[\d.]+) (-?[\d.]+)/g, (_, x, y) => at(x * w, y * height));
  const side = `C${at(-n * 1.04, height * .84)} ${at(-w, height * .68)} ${at(-w, height * START[top])}${edge}C${at(w, height * .66)} ${at(n * 1.04, height * .84)} ${at(n, height)}`;
  const tip = (x, y, r) => `${at(x - r, below(y) - r * .9)}C${at(x - r * .6, below(y) + r * .25)} ${at(x + r * .6, below(y) + r * .25)} ${at(x + r, below(y) - r * .9)}`, r = Math.max(.5, neck * (roots === 3 ? .095 : .075));
  // From the back of the neck around the root tips to the front of the neck. Roots lean back a little.
  const [back, front, bow] = roots === 3 ? [-.1 - .64 * apart, -.1 + .68 * apart, 1.14] : [-.2 - .58 * apart, -.2 + .62 * apart, 1.05], lean = width > 8 ? .14 : .32;
  const around = roots < 2 ? `C${at(-n * .98, below(.34))} ${at(-n * .74, below(.72))} ${tip(-n * lean, 1, r)}C${at(n * .42, below(.74))} ${at(n * .98, below(.4))} ${at(n, height)}`
    : `C${at(-n * 1.03, below(.3))} ${at(-n * bow, below(.62))} ${tip(n * back, .94, r)}C${at(-n * .5, below(.72))} ${at(-n * .26, below(.5))} ${at(-n * .03, below(.31))}C${at(n * .15, below(.46))} ${at(n * (front - .22), below(.74))} ${tip(n * front, 1, r)}C${at(n * (bow - .13), below(.74))} ${at(n * (bow + .03), below(.38))} ${at(n, height)}`;
  const neckline = `C${at(n * .5, height * 1.13)} ${at(-n * .5, height * 1.13)} ${at(-n, height)}Z`;
  return { width, height: height + length, crown: `M${at(-n, height)}${side}${neckline}`, root: `M${at(-n, height * .9)}L${at(-n, height)}${around}L${at(n, height * .9)}Z`,
    behind: roots === 1.5 ? `M${at(0, height)}C${at(n * .1, below(.5))} ${at(n * .08, below(.7))} ${tip(n * .5, .92, r)}C${at(n * 1.02, below(.7))} ${at(n, below(.4))} ${at(n, height)}Z` : roots === 3 ? `M${at(-n * .5, height)}C${at(-n * .52, below(.5))} ${at(-n * .38, below(.82))} ${tip(-n * .08, 1.05, r * 1.15)}C${at(n * .26, below(.82))} ${at(n * .44, below(.5))} ${at(n * .5, height)}Z` : "",
    whole: `M${at(-n, height)}${side}${around.replace(/^/, "M" + at(-n, height))}` };
}
const SHAPES = [UPPER, LOWER].map((row) => row.map(toothShape));

export function drawChart(host, anatomy, { select, hover }) {
  const W = 290, CELL = 14.5, GAP = 1, MIDDLE = 4, EDGE = 1, nodes = new Map(), ids = [Array.from({ length: 16 }, (_, i) => i + 1), Array.from({ length: 16 }, (_, i) => 32 - i)];
  const shape = (lower, i) => SHAPES[lower][i < 8 ? 7 - i : i - 8], room = (lower, scale) => ids[lower].reduce((s, _, i) => s + Math.max(CELL, shape(lower, i).width * scale), 0) + 15 * GAP + MIDDLE;
  let scale = 3; while (Math.max(room(0, scale), room(1, scale)) > W - 2 * EDGE) scale -= 0.01;
  const tall = (lower) => Math.max(...SHAPES[lower].map((s) => s.height)) * scale, top = 15, middle = top + tall(0), lowerTop = middle + 5, bottom = lowerTop + tall(1), svg = make("svg", { viewBox: `0 0 ${W} ${Math.ceil(bottom + 14)}` });
  ids.forEach((row, lower) => {
    let left = (W - room(lower, scale)) / 2;
    row.forEach((id, i) => {
      const { width, crown, root, behind, whole } = shape(lower, i), cell = Math.max(CELL, width * scale), x = left + cell / 2, tooth = anatomy.tooth(id), group = make("g", { class: `tooth${tooth ? "" : " missing"}` });
      // Crowns meet in the middle: upper teeth hang down to it, lower teeth stand up to it.
      const place = make("g", { transform: `translate(${x.toFixed(2)} ${(lower ? lowerTop : middle).toFixed(2)}) scale(${(i < 8 ? scale : -scale).toFixed(3)} ${(lower ? scale : -scale).toFixed(3)})` });
      if (tooth) {
        for (const [k, v] of Object.entries({ tabindex: "0", role: "button", "aria-label": `Tooth ${id}, ${tooth.anatomy}`, "aria-pressed": "false" })) group.setAttribute(k, v);
        group.append(make("rect", { x: left - GAP / 2, y: lower ? lowerTop - 2.5 : 0, width: cell + GAP, height: lower ? bottom + 16.5 - lowerTop : middle + 2.5, fill: "transparent", rx: 2 }));
        if (behind) place.append(make("path", { class: "behind", d: behind }));
        place.append(make("path", { class: "root", d: root }), make("path", { class: "crown", d: crown }));
        group.onclick = () => select(id); group.onpointerenter = () => hover(id); group.onpointerleave = () => hover(0);
        group.onkeydown = (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); select(id); } };
      } else place.append(make("path", { d: whole, "vector-effect": "non-scaling-stroke" }));
      const label = make("text", { x: x.toFixed(2), y: lower ? bottom + 11 : 9 }); label.textContent = id;
      group.append(place, label); svg.append(group); nodes.set(id, group); left += cell + GAP + (i === 7 ? MIDDLE : 0);
      if (i === 7) svg.append(make("path", { class: "middle", d: lower ? `M${(left - (MIDDLE + GAP) / 2).toFixed(2)} ${lowerTop}V${bottom.toFixed(2)}` : `M${(left - (MIDDLE + GAP) / 2).toFixed(2)} ${top}V${middle.toFixed(2)}` }));
    });
  });
  host.replaceChildren(svg);
  let hovered = 0, selected = 0;
  return {
    hover(id) { nodes.get(hovered)?.classList.remove("hover"); nodes.get(id)?.classList.add("hover"); hovered = id; },
    select(id) { for (const [n, on] of [[selected, false], [id, true]]) { nodes.get(n)?.classList.toggle("selected", on); nodes.get(n)?.setAttribute("aria-pressed", String(on)); } selected = id; },
  };
}

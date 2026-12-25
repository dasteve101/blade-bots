// The win rate chart: how often one fighter beats the red and the blue of every generation.
// data/winrates.json has a row and a column for each: red, blue of the first generation, red, blue of the next, ...
const $ = (id) => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const LINES = [["red", "#e0503c"], ["blue", "#5b84f0"]];
const GRID = "#33291f", INK = "#d8c8b0", SOFT = "#a89880", SURFACE = "#0c0907";
let data = null, at = null, views = [];
const pick = { side: "blue", gen: null };                    // gen null: the newest

const el = (name, attrs, text) => {
  const e = document.createElementNS(NS, name);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text != null) e.textContent = text;
  return e;
};
const percent = (v) => `${(100 * v).toFixed(v > 0 && v < 0.01 || v < 1 && v > 0.99 ? 1 : 0)}%`;
const gen = () => (data.gens.includes(pick.gen) ? pick.gen : data.gens.at(-1));

export async function openRates() {
  if (!data) $("ratesNote").textContent = "Loading...";
  try {
    const r = await fetch("data/winrates.json");
    const d = r.ok ? await r.json() : null;
    if (!d?.gens.length) throw new Error();
    data = d;
  } catch {
    if (!data) { $("ratesNote").textContent = "No results yet."; $("ratesBody").hidden = true; return; }
  }
  $("ratesBody").hidden = false;
  const c = data.gens.slice().reverse();
  if ($("rateGen").options.length !== c.length) $("rateGen").replaceChildren(...c.map((g) => new Option(`Gen ${g}`, g)));
  $("rateGen").value = gen();
  $("rateSide").value = pick.side;
  draw();
}

function draw() {
  if (!data || $("rates").hidden) return;
  const G = data.gens, me = 2 * G.indexOf(gen()) + (pick.side === "blue");
  views = G.map((g, i) => [0, 1].map((c) => {
    const j = 2 * i + c, n = data.fights[me][j];
    return n ? { rate: data.won[me][j] / n, drawn: (n - data.won[me][j] - data.won[j][me]) / n, n, self: j === me } : null;
  }));
  const svg = $("rateChart"), W = Math.max(260, svg.clientWidth), H = svg.clientHeight, L = 42, R = 40, T = 12, B = 40;
  // most early generations are close together: spread them out
  const far = (g) => Math.log((g + 100) / (G[0] + 100)), x = (g) => L + (far(g) / (far(G.at(-1)) || 1)) * (W - L - R), y = (v) => T + (1 - v) * (H - T - B);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const parts = [];
  for (const v of [0, 0.25, 0.75, 1]) parts.push(el("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: GRID }));
  parts.push(el("line", { x1: L, x2: W - R, y1: y(0.5), y2: y(0.5), stroke: SOFT, "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
  for (const v of [0, 0.25, 0.5, 0.75, 1]) parts.push(el("text", { x: L - 7, y: y(v) + 4, "text-anchor": "end", fill: SOFT }, `${100 * v}%`));
  let last = Infinity;                                       // from the newest back, so that one is always named
  for (const g of G.slice().reverse()) {
    if (![0, 200, 500].includes(g) && !/^[1235]0+$/.test(g) && g !== G.at(-1)) continue;
    const name = g < 1000 ? String(g) : `${g / 1000}k`, room = name.length * 8 + 10;
    if (last - x(g) < room) continue;
    last = x(g);
    parts.push(el("line", { x1: x(g), x2: x(g), y1: y(0), y2: y(0) + 4, stroke: SOFT }), el("text", { x: x(g), y: y(0) + 18, "text-anchor": "middle", fill: SOFT }, name));
  }
  parts.push(el("text", { x: (L + W - R) / 2, y: H - 5, "text-anchor": "middle", fill: SOFT }, "opponent's generation"));
  parts.push(el("line", { id: "rateAt", y1: T, y2: y(0), stroke: INK, visibility: "hidden" }));
  const ends = [];
  LINES.forEach(([, color], c) => {
    const pts = G.map((g, i) => [x(g), views[i][c]]).filter(([, v]) => v);
    parts.push(el("polyline", { points: pts.map(([a, v]) => `${a},${y(v.rate)}`).join(" "), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    for (const [a, v] of pts) parts.push(el("circle", { cx: a, cy: y(v.rate), r: 4, fill: color, stroke: SURFACE, "stroke-width": 2 }));
    if (pts.length) ends.push([y(pts.at(-1)[1].rate), percent(pts.at(-1)[1].rate)]);
  });
  if (ends.length < 2 || Math.abs(ends[0][0] - ends[1][0]) > 14) for (const [h, t] of ends) parts.push(el("text", { x: W - R + 8, y: h + 4, fill: INK }, t));
  svg.replaceChildren(...parts);
  svg.at = G.map(x);
  const who = `${pick.side[0].toUpperCase()}${pick.side.slice(1)} ${gen()}`;
  $("rateTitle").textContent = `How often ${who} wins`;
  svg.setAttribute("aria-label", `${$("rateTitle").textContent}, against the red and the blue of each generation. The numbers are in the table below.`);
  $("rateTable").replaceChildren(...G.map((g, i) => {
    const tr = document.createElement("tr");
    for (const t of [g, ...views[i].map((v) => (v ? percent(v.rate) : "-"))]) tr.appendChild(document.createElement("td")).textContent = t;
    return tr;
  }).reverse());
  const n = views.flat().filter(Boolean).map((v) => v.n), least = Math.min(...n), most = Math.max(...n);
  $("ratesNote").textContent = `${least === most ? least : `${least} to ${most}`} fights against each. A draw is not a win.` +
    (least < data.aim ? ` More are being fought, up to ${data.aim}.` : "");
  show(null);
}

function show(i) {
  at = i;
  const tip = $("rateTip"), line = $("rateAt"), svg = $("rateChart");
  tip.hidden = i === null;
  line?.setAttribute("visibility", i === null ? "hidden" : "visible");
  if (i === null) return;
  const X = svg.at[i];
  line.setAttribute("x1", X); line.setAttribute("x2", X);
  const row = (v, c) => {
    const p = document.createElement("p"), key = document.createElement("i"), b = document.createElement("b");
    key.style.background = LINES[c][1];
    b.textContent = v ? percent(v.rate) : "-";
    p.append(key, b, ` against ${v?.self ? "itself" : LINES[c][0]}${v?.drawn ? `, ${percent(v.drawn)} drawn` : ""}`);
    return p;
  };
  const head = document.createElement("p");
  head.textContent = `Generation ${data.gens[i]}`;
  tip.replaceChildren(head, ...views[i].map(row));
  const wide = svg.clientWidth;
  tip.style.left = `${Math.max(0, Math.min(wide - tip.offsetWidth, X < wide / 2 ? X + 12 : X - 12 - tip.offsetWidth))}px`;
}

const nearest = (e) => {
  const svg = $("rateChart"), X = e.clientX - svg.getBoundingClientRect().left;
  return svg.at?.reduce((best, x, i) => (Math.abs(x - X) < Math.abs(svg.at[best] - X) ? i : best), 0) ?? null;
};
for (const type of ["pointermove", "pointerdown"]) $("rateChart").addEventListener(type, (e) => show(nearest(e)));
$("rateChart").addEventListener("pointerleave", (e) => e.pointerType === "mouse" && show(null));
$("rateChart").addEventListener("blur", () => show(null));
$("rateChart").addEventListener("keydown", (e) => {
  const step = { ArrowLeft: -1, ArrowRight: 1 }[e.code];
  if (!step || !data) return;
  e.preventDefault();
  show(Math.max(0, Math.min(data.gens.length - 1, (at ?? (step > 0 ? -1 : data.gens.length)) + step)));
});
$("rateSide").onchange = () => { pick.side = $("rateSide").value; $("rateSide").blur(); draw(); };
$("rateGen").onchange = () => { pick.gen = Number($("rateGen").value); $("rateGen").blur(); draw(); };
addEventListener("resize", draw);

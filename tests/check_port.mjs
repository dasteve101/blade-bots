// Compares web/sim.js and web/brain.js with the Python reference, one tick at a time.
import { readFileSync } from "node:fs";
import { Fight } from "../web/sim.js";
import { CpuBrains } from "../web/brain.js";
import { croucher } from "../web/scripted.js";
const dir = process.argv[2], { model, cases } = JSON.parse(readFileSync(`${dir}/golden.json`));
const err = { obs: [], act: [], low: [], target: [], x: [], q: [], v: [], dmg: [], clash: [], cut: [], gone: [], down: [], still: [], foot: [], stab: [], side: [], bend: [], bendv: [] };
const diff = (a, b) => { const f = [a].flat(9), g = [b].flat(9); if (f.length !== g.length) throw Error(`size ${f.length} vs ${g.length}`); return Math.max(...f.map((v, i) => Math.abs(v - g[i]))); };
const bin = (s) => new Float32Array(new Uint8Array(readFileSync(`${dir}/${s}.bin`)).buffer).subarray(0, -1);
const brains = new CpuBrains(model.layers, [bin("red"), bin("blue")]);
let after = 0, maimed = 0, hits = 0, stabs = 0, clashes = 0, n = 0, ms = 0;
for (const c of cases) for (let i = 0; i < c.obs.length; i++) {
  const f = new Fight(model);
  for (const k of Object.keys(c.before)) f[k] = structuredClone(c.before[k][i]);
  f.t = c.t[i];
  f.power = f.beaten.map((b) => (b ? model.beaten : 1));
  const obs = [f.observe(0), f.observe(1)], act = await brains.act(obs), nt = f.moves;
  err.obs.push(diff(obs.map((o) => [...o]), c.obs[i]));
  err.act.push(diff(act.map((a) => [...a]), c.act[i]));
  err.low.push(diff(obs.map((o, r) => [...croucher(model, f.free, o, c.time[i][r])]), c.low[i]));
  if (!c.staged) err.target.push(diff([0, 1].map((r) => f.actionToTarget(c.play[i][r].slice(0, nt))), c.target_in[i]));
  const t0 = performance.now(), ev = f.tick(c.target_in[i]);
  ms += performance.now() - t0; n++;
  for (const k of ["x", "q", "v", "cut", "down", "still", "foot", "side", "bend", "bendv"]) err[k].push(diff(f[k], c.after[k][i]));
  err.gone.push(diff([f.gone(0), f.gone(1)], c.gone[i]));
  err.dmg.push(diff(ev.dmg, c.dmg[i])); err.clash.push(diff(ev.clash, c.clash[i])); err.stab.push(diff(ev.stab, c.stab[i]));
  stabs += c.stab[i].some((d) => d > 0);
  after += c.before.sealed[i];
  maimed += c.before.cut[i].flat().some((v) => v >= 1);
  hits += c.dmg[i].some((d) => d > 0); clashes += c.clash[i] > 0;
}
const limit = { obs: 2e-3, act: 5e-3, low: 5e-3, target: 1e-5, x: 2e-3, q: 1e-2, v: 0.5, dmg: 0.02, clash: 0.5, cut: 0.02, gone: 0, down: 1e-5, still: 1e-5, foot: 0, stab: 0, side: 0, bend: 2e-3, bendv: 0.2 };
let bad = 0;
for (const [k, e] of Object.entries(err)) {
  e.sort((a, b) => a - b);
  const p99 = e[Math.floor(e.length * 0.99)], ok = p99 <= limit[k];
  bad += !ok;
  console.log(`${ok ? "PASS" : "FAIL"} ${k.padEnd(7)} median ${e[e.length >> 1].toExponential(1)}  p99 ${p99.toExponential(1)}  worst ${e.at(-1).toExponential(1)}`);
}
console.log(`${n} states, ${maimed} with missing parts, ${after} after the win, ${hits} with blade hits (${stabs} stabs), ${clashes} with blade clashes; JS physics ${(ms / n).toFixed(2)} ms per tick`);
process.exit(bad ? 1 : 0);

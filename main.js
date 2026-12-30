import * as THREE from "three";
import { buildWorld, buildRobot, Sparks, Trails, buildPost } from "./world.js";
import { santa, grump } from "./looks.js";
import { Hud } from "./hud.js";
import { Fight, HEADS, CUTS, HITS, CLASH, DOWN, STABS, TAPS, FEET } from "./sim.js";
import { makeBrains } from "./brain.js";
import { croucher } from "./scripted.js";
import { openRates } from "./rates.js";

const $ = (id) => document.getElementById(id);
const M = await (await fetch("data/model.json")).json();

const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: false });
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFShadowMap;
const { scene, flash, sky, setDisc } = buildWorld(M.arena, renderer);
const robots = [buildRobot(scene, M, "red"), buildRobot(scene, M, "blue")];
const parts = robots.flatMap((r) => r.bodies.slice(0, 10)), heads = robots.map((r) => r.bodies[10]);
const sparks = new Sparks(scene, M.arena), trails = new Trails(scene, M);
const post = buildPost();
const hud = new Hud($("hud"));
const camera = new THREE.PerspectiveCamera(72, 1, 0.05, 200);
camera.up.set(0, 0, 1);

let picture = 480;                                          // height of the picture in pixels; less on slow machines
const HUD_LINES = 240;
let lift = 0;                                               // room under the status bar for the slider, in its lines
function resize() {
  // in portrait, size by width instead so the status bar still fits
  const aspect = innerWidth / innerHeight, size = (n) => { const h = Math.round(Math.max(n, n / aspect)); return [Math.round(h * aspect), h]; };
  const [w, h] = size(picture);
  renderer.setPixelRatio(1);
  renderer.setSize(w, h, false);
  post.setSize(w, h);
  hud.size(...size(HUD_LINES));
  camera.aspect = w / h;
  const side = Math.tan((25 * Math.PI) / 180);              // always see at least 50 degrees across
  camera.fov = Math.max(72, (Math.atan(side / camera.aspect) * 360) / Math.PI);
  camera.updateProjectionMatrix();
  lift = Math.ceil(($("reel").offsetHeight * $("hud").height) / innerHeight);
}
addEventListener("resize", resize);
resize();

// ---- sound: short synthesized clangs, quieter with distance --------------------
let ac = null, noise = null, sound = true;
function wakeAudio() {
  if (ac) return;
  ac = new AudioContext();
  noise = ac.createBuffer(1, ac.sampleRate * 0.3, ac.sampleRate);
  const d = noise.getChannelData(0);
  for (let i = 0; i < d.length; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / d.length) ** 3;
  for (const k of ["fight", "red", "blue", "draw", "flawless"])
    fetch(`voice/${k}.mp3`).then((r) => r.arrayBuffer()).then((b) => ac.decodeAudioData(b)).then((b) => (lines[k] = b)).catch(() => {});
}
// ---- the announcer: recorded lines -------------------------------------------------
const lines = {};
let speaking = null;
function hush() {
  if (!speaking) return;
  speaking.vol.gain.setTargetAtTime(0, ac.currentTime, 0.04);
  for (const src of speaking.said) src.stop(ac.currentTime + 0.3);
  speaking = null;
}
const THEN = { red: 2.0, blue: 1.65 };                      // seconds into the winner's call at which another line can follow
function announce(line, then) {
  if (!ac || !sound || !lines[line]) return false;
  hush();
  const vol = ac.createGain(), said = [], t = ac.currentTime;
  vol.gain.value = 0.9; vol.connect(ac.destination);
  for (const [k, at] of [[line, t], [then, t + THEN[line]]]) {
    if (!lines[k]) continue;
    const src = ac.createBufferSource();
    src.buffer = lines[k]; src.connect(vol); src.start(at);
    said.push(src);
  }
  speaking = { said, vol };
  return true;
}
// Did the winner get through the whole fight without a cut? What it lacked from the start does not count.
function unhurt({ winner, tick }) {
  if (!winner) return false;
  const o = CUTS + (winner === "blue" ? 10 : 0), was = frames[0], now = frames[tick];
  return now.subarray(o, o + 10).every((v, i) => v <= was[o + i]);
}
function clang(pos, power, metal) {
  if (!ac || !sound) return;
  const v = Math.min(0.5, power) / (1 + camera.position.distanceTo(pos) * 0.25), t = ac.currentTime;
  const out = ac.createGain();
  out.gain.value = v; out.connect(ac.destination);
  const n = ac.createBufferSource(), f = ac.createBiquadFilter();
  n.buffer = noise; f.type = "bandpass"; f.frequency.value = metal ? 3200 : 500; f.Q.value = 0.8;
  n.connect(f).connect(out); n.start(t);
  for (const r of metal ? [1, 1.48, 2.76] : [1, 1.3]) {
    const o = ac.createOscillator(), g = ac.createGain();
    o.type = metal ? "triangle" : "square";
    o.frequency.setValueAtTime((metal ? 900 : 110) * r * (0.9 + Math.random() * 0.2), t);
    g.gain.setValueAtTime(0.35, t); g.gain.exponentialRampToValueAtTime(0.001, t + (metal ? 0.35 : 0.16));
    o.connect(g).connect(out); o.start(t); o.stop(t + 0.4);
  }
}

// ---- fight engine: physics and brains run here, ahead of playback --------
const RULES = { seconds: 60, down: M.down_seconds, aftermath: 200 };
const pick = { run: null, red: "latest", blue: "latest", gpu: true, start: "whole", ring: M.arena };
let frames = [], head = 0, done = 0, over = false, result = null;
let paused = false, speed = 1, names = ["", ""], notice = "LOADING", clashCool = 0, backend = "", session = 0;
const score = { red: 0, blue: 0 };

// "Latest" is the brain still in training, or in the published copy the newest one there
const chosen = (side) => (pick[side] === "latest" && runs[pick.run]?.latest === false ? runs[pick.run].ckpts.at(-1) : pick[side]);
const CROUCHER = "croucher";                              // follows a script, so it has no brain; any will do for the unused place
async function loadBrain(side) {
  const name = pick[side] === CROUCHER ? runs[pick.run]?.ckpts[0] ?? "latest" : chosen(side);
  const r = await fetch(`data/brains/${pick.run}/${name}.${side}.bin`);
  if (!r.ok) throw new Error("NO FIGHTERS YET - TRAIN FIRST");
  const w = new Float32Array(await r.arrayBuffer());      // the last number says whether it learned to turn its feet
  return { weights: w.subarray(0, -1), ankles: w.at(-1) === 1 };
}
const label = (c) => {
  if (pick[c] === CROUCHER) return "CROUCHER";
  const f = chosen(c), n = f === "latest" ? runs[pick.run]?.metrics.at(-1)?.iter : Number(f.slice(5));
  return Number.isFinite(n) ? `GEN ${n}` : "";
};

async function newFight() {
  const me = ++session, live = () => me === session;       // a newer fight cancels this one
  let brains = null;
  try {
    if (pick.red === "latest" || pick.blue === "latest") await loadState();
    const loaded = await Promise.all([loadBrain("red"), loadBrain("blue")]), weights = loaded.map((b) => b.weights), scripted = [pick.red === CROUCHER, pick.blue === CROUCHER];
    const fight = new Fight(M, scripted, pick.ring, loaded.map((b, r) => scripted[r] || !b.ankles));
    // as in some training fights: each has lost an arm or a leg, left or right, whole or from the elbow or knee
    if (pick.start === "limb") for (const c of fight.cut) c[2 + Math.floor(Math.random() * 8)] = 1;
    const see = () => [fight.observe(0), fight.observe(1)];
    const made = await makeBrains(M.layers, weights, see(), pick.gpu);
    brains = made.brains;
    if (!live()) return;
    backend = brains.name;
    $("backend").textContent = brains.name === "WEBGPU" ? "Brains are running on WebGPU." : `Brains are running on the CPU (${made.why}).`;
    frames = []; callout = null; head = 0; done = 0; over = false; result = null; notice = "";
    held = replayed = false; span = SPAN;
    names = [label("red"), label("blue")];
    const sides = [pick.red, pick.blue];
    sparks.clear();
    setDisc(sparks.R = fight.arena);
    let after = 0, began = performance.now();
    while (live() && !over) {
      // once well ahead of playback, go on at a third of the time at most: the slider gets the whole fight, the picture stays smooth
      if (frames.length - head > 45) await new Promise((r) => setTimeout(r, Math.max(4, 2 * (performance.now() - began))));
      if (!live()) return;
      began = performance.now();
      const seen = see(), acts = await brains.act(seen), n = fight.moves;
      sides.forEach((s, r) => { if (s === CROUCHER) acts[r] = croucher(M, fight.free, seen[r], fight.t); });
      for (let k = 0; k < M.chunk; k++) {
        const ev = fight.tick(acts.map((a) => fight.actionToTarget(a.subarray(k * n, (k + 1) * n))));
        if (live()) frames.push(fight.frame(ev));
      }
      fight.t += M.chunk * M.tick;
      if (!live()) return;
      if (result) { after += M.chunk; over = after >= RULES.aftermath; continue; }
      const j = fight.judge(RULES.seconds, RULES.down);
      if (j) {
        result = { winner: j.winner, reason: j.reason, legs: j.legs, tick: frames.length - 1 };
        fight.sealed = true;                                // no more cutting after the bell
        fight.power = j.lost.map((l) => (l ? M.beaten : 1));    // the beaten robot goes limp
      }
    }
  } catch (e) {
    if (live()) { console.error(e); notice = e.message.toUpperCase(); setTimeout(() => live() && newFight(), 5000); }
  } finally {
    brains?.destroy();
  }
}

const qa = new THREE.Quaternion(), qb = new THREE.Quaternion(), hitAt = new THREE.Vector3();
function pose(f) {
  const i = Math.min(Math.floor(f), frames.length - 1), j = Math.min(i + 1, frames.length - 1), k = f - i;
  const A = frames[i], B = frames[j];
  for (let b = 0; b < 22; b++) {
    const o = b * 7, p = b < 20 ? parts[b] : heads[b - 20];
    p.position.set(A[o] + (B[o] - A[o]) * k, A[o + 1] + (B[o + 1] - A[o + 1]) * k, A[o + 2] + (B[o + 2] - A[o + 2]) * k);
    qa.set(A[o + 4], A[o + 5], A[o + 6], A[o + 3]); qb.set(B[o + 4], B[o + 5], B[o + 6], B[o + 3]);
    p.quaternion.copy(qa.slerp(qb, k));
  }
  robots.forEach((r, i) => r.feet.forEach((foot, s) => {
    const o = FEET + i * 4 + s * 2, at = (e) => A[o + e] + (B[o + e] - A[o + e]) * k;
    foot.rotation.set(at(0), at(1), 0, "YXZ");              // roll, then pitch
  }));
}
const PART_NAME = ["HEAD", "", "ARM", "FOREARM", "ARM", "FOREARM", "LEG", "SHIN", "LEG", "SHIN"];
let callout = null;
function showWounds(f) {
  robots.forEach((r, i) => r.wounds.forEach(({ part, pair }) => {
    const c = f[CUTS + i * 10 + part], s = c >= 1 ? 1 : c > 0.2 ? 0.35 + c * 0.6 : 0;
    for (const m of pair) { m.visible = s > 0; m.scale.setScalar(s || 1); }
  }));
}
function severed(f, was) {
  for (let i = 0; i < 20; i++) {
    const o = CUTS + i;
    if (f[o] < 1 || was[o] >= 1) continue;
    const r = i / 10 | 0, part = i % 10, at = robots[r].wounds[part].pair[0].getWorldPosition(new THREE.Vector3());
    sparks.burst(at.x, at.y, at.z, 70, [1, 0.45, 0.1], 4);
    flash.position.copy(at); flash.intensity = 22;
    clang(at, 0.5, true); clang(at, 0.5, false);
    if (PART_NAME[part]) callout = { text: `${r ? "BLUE" : "RED"} LOSES ${/^[AEIOU]/.test(PART_NAME[part]) ? "AN" : part ? "A" : "ITS"} ${PART_NAME[part]}`, color: r ? "#7098ff" : "#ff5038", until: head + 80 };
  }
}
function scorch(f, was) {                                  // marks on the floor under every cut
  const around = (x, y, n, wide) => { for (let i = 0; i < n; i++) sparks.stain(x + (Math.random() - 0.5) * wide, y + (Math.random() - 0.5) * wide); };
  for (let i = 0; i < 20; i++) if (f[CUTS + i] >= 1 && was[CUTS + i] < 1) around(f[i * 7], f[i * 7 + 1], 14, 1.6);
  for (let h = 0; h < 4; h++) { const o = HITS + h * 4; if (f[o] > 0) around(f[o + 1], f[o + 2], 1 + f[o] * 10, 0.8); }
}
function effects(f, was) {
  scorch(f, was);
  severed(f, was);
  for (let h = 0; h < 4; h++) {
    const o = HITS + h * 4, d = f[o] * 60, tap = f[TAPS + h];      // share of a part cut through, as a strength
    if (tap > 0) {                                         // it landed, but too soon after that blade's last cut
      hitAt.set(f[o + 1], f[o + 2], f[o + 3]);
      sparks.burst(hitAt.x, hitAt.y, hitAt.z, 4 + Math.min(8, tap), [0.9, 0.85, 0.75], 1.6);
      clang(hitAt, 0.05 + Math.min(12, tap) * 0.008, false);
    }
    if (d <= 0) continue;
    if (f[STABS + h] && !(callout && head < callout.until)) callout = { text: `${h < 2 ? "RED" : "BLUE"} STABS`, color: h < 2 ? "#ff5038" : "#7098ff", until: head + 40 };
    hitAt.set(f[o + 1], f[o + 2], f[o + 3]);
    sparks.burst(hitAt.x, hitAt.y, hitAt.z, 8 + Math.min(40, d * 2), [1, 0.62, 0.15], 2 + d * 0.08);
    flash.position.copy(hitAt); flash.intensity = Math.max(flash.intensity, 4 + d * 0.8);
    clang(hitAt, 0.12 + d * 0.02, false);
  }
  clashCool -= 1;
  if (f[CLASH] > 1.5 && clashCool <= 0) {
    clashCool = 8;
    hitAt.set(f[CLASH + 1], f[CLASH + 2], f[CLASH + 3]);
    sparks.burst(hitAt.x, hitAt.y, hitAt.z, 10, [1, 0.95, 0.8], 2.5);
    flash.position.copy(hitAt); flash.intensity = Math.max(flash.intensity, 5);
    clang(hitAt, 0.05 + f[CLASH] * 0.03, true);
  }
}

// ---- the slider along the bottom: any part of the fight again, as in a video ------------
const SPAN = 600;                                           // frames it shows until the length of the fight is known, if that is longer
let span = SPAN, held = false, replayed = false;            // held: being dragged, so the fight waits
function seek(to) {
  if (!frames.length) return;
  const was = done;
  head = Math.max(0, Math.min(frames.length - 1, to)); done = Math.floor(head);
  sparks.jump(done);
  for (let i = was + 1; i <= done; i++) { sparks.now = i; scorch(frames[i], frames[i - 1]); }
  callout = null; clashCool = 0; flash.intensity = 0; replayed = true;
  hush();
  if (head < 50) opened = null;                             // so the announcer says it again
  if (result && head < result.tick) said = null;
}
function drag(e) {
  const r = $("rail").getBoundingClientRect();
  seek(((e.clientX - r.left) / r.width) * span);
}
$("reel").addEventListener("pointerdown", (e) => {
  if (e.button || !frames.length) return;
  $("reel").setPointerCapture(e.pointerId); held = true; drag(e);
});
$("reel").addEventListener("pointermove", (e) => { if (held && $("reel").hasPointerCapture(e.pointerId)) drag(e); });
for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) $("reel").addEventListener(type, () => { held = false; wakeAudio(); $("reel").blur(); });
function showReel(dt) {
  const end = Math.max(1, frames.length - 1), at = (id, k) => ($(id).style.transform = `scaleX(${Math.min(1, k).toFixed(4)})`);
  if (!held) span += ((over ? end : Math.max(SPAN, end * 1.2)) - span) * (1 - Math.exp(-9 * dt));      // stays put under a finger
  at("ready", end / span); at("past", head / span);
  $("knob").style.left = `${Math.min(100, (100 * head) / span).toFixed(2)}%`;
  const s = (head / 60).toFixed(0);
  if ($("reel").ariaValueNow !== s) Object.assign($("reel"), { ariaValueNow: s, ariaValueMax: (end / 60).toFixed(0), ariaValueText: `${s} seconds` });
}

// ---- camera and controls -----------------------------------------------------------
const keys = new Set();
let yaw = 0, pitch = 0, auto = true, orbit = 0, showHud = true;
let elev = 0.18, zoom = 1, spin = true;                     // orbit camera: height angle, distance factor, slow turn
const setZoom = (z) => (zoom = Math.max(0.4, Math.min(4, z)));
const PANELS = ["menu", "info", "rates"], reading = () => PANELS.some((p) => !$(p).hidden);
const locked = () => document.pointerLockElement === $("view");
let touching = matchMedia("(hover: none) and (pointer: coarse)").matches;
$("view").addEventListener("click", () => {
  wakeAudio();
  if (!reading() && !touching) $("view").requestPointerLock()?.catch?.(() => {});
});
document.addEventListener("pointerlockchange", () => { if (locked()) takeControl(); else keys.clear(); });
function takeControl() {
  if (!auto) return;
  const d = camera.getWorldDirection(new THREE.Vector3());
  yaw = Math.atan2(d.y, d.x); pitch = Math.asin(d.z); auto = false;
}
addEventListener("mousemove", (e) => {
  if (!locked()) return;
  yaw -= e.movementX * 0.0022;
  pitch = Math.max(-1.55, Math.min(1.55, pitch - e.movementY * 0.0022));
});

// Touch: one finger moves over a dome around the fight, two fingers pinch to zoom.
const fingers = new Map(), fling = { x: 0, y: 0 };
const spread = () => { const [a, b] = [...fingers.values()]; return Math.max(20, Math.hypot(a.x - b.x, a.y - b.y)); };
function swing(dx, dy) {
  const k = 3.6 / Math.min(innerWidth, innerHeight);        // a swipe across the screen is about half a turn
  orbit -= dx * k;
  elev = Math.max(0.03, Math.min(1.5, elev + dy * k * 0.7));
}
addEventListener("pointerdown", (e) => (touching = e.pointerType !== "mouse"), true);
$("view").addEventListener("pointerdown", (e) => {
  if (e.pointerType === "mouse") return;
  $("view").setPointerCapture(e.pointerId);
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
  auto = true; spin = false; fling.x = fling.y = 0;
});
$("view").addEventListener("pointermove", (e) => {
  const f = fingers.get(e.pointerId);
  if (!f) return;
  const before = fingers.size === 2 ? spread() : 0, dx = e.clientX - f.x, dy = e.clientY - f.y;
  const dt = Math.max(1, e.timeStamp - f.t) / 1000;
  fingers.set(e.pointerId, { x: e.clientX, y: e.clientY, t: e.timeStamp });
  if (before) setZoom((zoom * before) / spread());
  else if (fingers.size === 1) {
    swing(dx, dy);
    fling.x += (dx / dt - fling.x) * 0.4; fling.y += (dy / dt - fling.y) * 0.4;
  }
});
for (const type of ["pointerup", "pointercancel"]) $("view").addEventListener(type, (e) => {
  const f = fingers.get(e.pointerId);
  if (!f) return;
  if (type === "pointerup") wakeAudio();
  if (fingers.size > 1 || e.timeStamp - f.t > 80) fling.x = fling.y = 0;   // only a real flick keeps gliding
  fingers.delete(e.pointerId);
});
$("view").addEventListener("wheel", (e) => { if (auto) { setZoom(zoom * Math.exp(e.deltaY * 0.001)); e.preventDefault(); } }, { passive: false });

const MOVE = ["KeyW", "KeyA", "KeyS", "KeyD", "Space", "KeyC"];
addEventListener("keydown", (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || e.target.tagName === "SELECT") return;
  if (MOVE.includes(e.code) && !reading()) { takeControl(); e.preventDefault(); }
  if ((e.code === "ArrowLeft" || e.code === "ArrowRight") && !e.target.closest?.(".panel")) { seek(head + (e.code === "ArrowLeft" ? -60 : 60)); e.preventDefault(); }
  keys.add(e.code);
  if (e.repeat) return;
  wakeAudio();
  switch (e.code) {
    case "KeyN": newFight(); break;
    case "KeyP": togglePause(); break;
    case "KeyF": cycleSpeed(); break;
    case "KeyO": document.exitPointerLock?.(); auto = spin = true; elev = 0.18; zoom = 1; break;
    case "KeyH": showHud = !showHud; $("reel").hidden = !showHud; resize(); break;
    case "KeyK": sound = !sound; if (!sound) hush(); break;
    case "KeyM": toggleMenu(); break;
    case "KeyI": toggleInfo(); break;
    case "KeyR": if (!$("toRates").hidden) toggleRates(); break;
  }
});
function togglePause() { paused = !paused; $("tPause").textContent = paused ? "Play" : "Pause"; }
function cycleSpeed() {
  speed = speed === 1 ? 0.35 : speed === 0.35 ? 0.1 : 1;
  $("tSlow").textContent = speed === 1 ? "Slow" : speed === 0.35 ? "Slower" : "Normal";   // what the next press does
}
for (const [id, act] of [["tMenu", () => toggleMenu()], ["tNew", newFight], ["tPause", togglePause], ["tSlow", cycleSpeed]])
  $(id).onclick = (e) => { wakeAudio(); act(); e.currentTarget.blur(); };
$("close").onclick = () => toggleMenu();
$("toRates").onclick = $("ratesClose").onclick = (e) => { e.currentTarget.blur(); toggleRates(); };
$("about").onclick = $("infoClose").onclick = (e) => { e.currentTarget.blur(); toggleInfo(); };
addEventListener("keyup", (e) => keys.delete(e.code));
addEventListener("blur", () => keys.clear());

const vel = new THREE.Vector3(), want = new THREE.Vector3(), focus = new THREE.Vector3(0, 0, 1), mid = new THREE.Vector3();
function moveCamera(dt) {
  if (auto) {
    mid.copy(parts[0].position).add(parts[10].position).multiplyScalar(0.5);
    mid.z = Math.max(0.2, Math.min(1, mid.z));
    const gap = parts[0].position.distanceTo(parts[10].position);
    focus.lerp(mid, 1 - Math.exp(-3 * dt));
    if (spin) orbit += dt * 0.18;
    if (!fingers.size) {
      swing(fling.x * dt, fling.y * dt);
      const k = Math.exp(-5 * dt);
      fling.x *= k; fling.y *= k;
    }
    const r = Math.min(6.2, 2.5 + gap * 0.75) * zoom, flat = Math.cos(elev) * r;
    camera.position.set(focus.x + Math.cos(orbit) * flat, focus.y + Math.sin(orbit) * flat, Math.max(0.15, focus.z + Math.sin(elev) * r));
    camera.lookAt(focus);
    return;
  }
  const cp = Math.cos(pitch), k = (c) => (keys.has(c) ? 1 : 0);
  const fw = k("KeyW") - k("KeyS"), rt = k("KeyD") - k("KeyA"), up = k("Space") - k("KeyC");
  want.set(Math.cos(yaw) * cp * fw + Math.sin(yaw) * rt, Math.sin(yaw) * cp * fw - Math.cos(yaw) * rt, Math.sin(pitch) * fw + up);
  if (want.lengthSq() > 1) want.normalize();
  want.multiplyScalar(k("ShiftLeft") || k("ShiftRight") ? 13 : 5);
  vel.lerp(want, 1 - Math.exp(-12 * dt));
  camera.position.addScaledVector(vel, dt).clampLength(0, 60);
  camera.lookAt(camera.position.x + Math.cos(yaw) * cp, camera.position.y + Math.sin(yaw) * cp, camera.position.z + Math.sin(pitch));
}

// ---- menu ------------------------------------------------------------------------------
let runs = {}, fresh = true;                               // fresh: nobody has picked fighters yet
async function loadState() {
  const s = await (await fetch("data/state.json")).json();
  runs = s.runs;
  const list = Object.keys(runs);
  if (!pick.run || !runs[pick.run]) pick.run = runs[s.default] ? s.default : list[0] ?? s.default;
  if (fresh) pick.red = pick.blue = runs[pick.run]?.best ?? "latest";      // the published copy may start with its strongest, not its newest
  fresh = false;
  fill($("run"), list.map((r) => [r, r]), pick.run);
  const c = (runs[pick.run]?.ckpts ?? []).slice().reverse().map((n) => [n, "Generation " + Number(n.slice(5))]);
  $("startRow").hidden = $("ringRow").hidden = runs[pick.run]?.latest === false;       // only for watching training at home
  const extra = runs[pick.run]?.latest === false ? [] : [[CROUCHER, "Croucher (scripted)"]];      // a training partner, not in the published copy
  for (const k of ["red", "blue"]) fill($(k), [["latest", "Latest"], ...extra, ...c], pick[k]);
  chart(runs[pick.run]?.metrics ?? []);
}
function fill(sel, opts, value) {
  // leave the list alone unless it really changed: rebuilding it closes it under the user's cursor
  const same = opts.length === sel.options.length && opts.every(([v], i) => sel.options[i].value === v);
  if (!same && (document.activeElement !== sel || !opts.some(([v]) => v === sel.value))) sel.replaceChildren(...opts.map(([v, t]) => new Option(t, v)));
  if (sel.value !== value) sel.value = value;
}
$("run").onchange = () => { pick.run = $("run").value; pick.red = pick.blue = "latest"; fresh = true; $("run").blur(); score.red = score.blue = 0; newFight(); };
for (const k of ["red", "blue"]) $(k).onchange = () => { pick[k] = $(k).value; $(k).blur(); score.red = score.blue = 0; newFight(); };
$("start").onchange = () => { pick.start = $("start").value; $("start").blur(); score.red = score.blue = 0; newFight(); };
const across = () => ($("ringSize").textContent = `${(2 * $("ring").value).toFixed(1)} m across`);
Object.assign($("ring"), { min: 1.75, max: M.arena, step: 0.25, value: M.arena });
across();
$("ring").oninput = across;
$("ring").onchange = () => { pick.ring = Number($("ring").value); $("ring").blur(); score.red = score.blue = 0; newFight(); };
// costumes change on the spot, without a new fight
const LOOKS = { santa, grump };
["redLook", "blueLook"].forEach((id, r) => ($(id).onchange = () => { robots[r].wear(LOOKS[$(id).value]); $(id).blur(); }));
$("gpu").onchange = () => { pick.gpu = $("gpu").checked; newFight(); };
$("go").onclick = () => { score.red = score.blue = 0; newFight(); toggleMenu(); };
function toggle(panel) {                                    // one at a time; true if it is open now
  for (const p of PANELS) $(p).hidden = p !== panel || !$(p).hidden;
  if ($(panel).hidden) return false;
  document.exitPointerLock?.(); keys.clear();
  return true;
}
const toggleInfo = () => toggle("info"), toggleMenu = () => toggle("menu") && loadState(), toggleRates = () => toggle("rates") && openRates();
function chart(rows) {
  const c = $("chart"), g = c.getContext("2d"), W = c.width, H = c.height;
  g.clearRect(0, 0, W, H);
  if (rows.length < 2) { $("stats").textContent = "No training history yet."; return; }
  const max = Math.max(2, ...rows.map((r) => r.cuts)), last = rows.at(-1);
  const line = (key, top, color) => {
    g.strokeStyle = color; g.lineWidth = 4; g.beginPath();
    rows.forEach((r, i) => g.lineTo((i / (rows.length - 1)) * W, H - 6 - (r[key] / top) * (H - 40)));
    g.stroke();
  };
  line("cuts", max, "#e8a030");
  line("beheaded", 1, "#d8d0c0");
  g.font = "20px monospace";
  g.fillStyle = "#e8a030"; g.fillText("parts cut per fight", 8, 22);
  g.fillStyle = "#d8d0c0"; g.fillText("beheadings", 262, 22);
  $("stats").textContent = `Generation ${last.iter}, ${(last.steps / 1e6).toFixed(0)}M samples. Average fight: ${last.seconds.toFixed(1)} s, ` +
    `${last.cuts.toFixed(1)} parts cut off. Ended by ` + [["beheaded", "beheading"], ["halved", "cut in half"], ["disarmed", "disarming"],
      ["knockdown", "going down"], ["ringout", "ring-out"], ["timeout", "time"]].map(([k, t]) => `${t} ${(last[k] * 100).toFixed(0)}%`).join(", ") + ".";
}

// ---- keep it smooth: a device that cannot manage the full picture gets a smaller one -----
let slow = 0, seen = 0;
function pace(dt) {
  if (document.hidden || picture <= 300) return;
  seen++; slow += dt > 0.03;
  if (seen < 90) return;
  if (slow > 60) { picture = picture > 400 ? 360 : 300; resize(); }
  seen = slow = 0;
}

// ---- main loop ------------------------------------------------------------------------------
const HOW = { beheaded: "OFF WITH ITS HEAD", halved: "CUT IN HALF", disarmed: "DISARMED", ringout: "INTO THE VOID", knockdown: "KNOCKED DOWN", timeout: "OUT OF TIME" };
let then = performance.now(), endWait = 0, counted = null, said = null, opened = null;
function loop(now) {
  requestAnimationFrame(loop);
  const dt = Math.min(0.05, (now - then) / 1000);
  then = now;
  const sdt = paused || held ? 0 : dt * speed;
  if (frames.length) {
    head = Math.min(head + sdt * 60, frames.length - 1);
    pose(head);
    trails.update(frames, head);
    showWounds(frames[Math.floor(head)]);
    while (done < Math.floor(head)) { sparks.now = ++done; effects(frames[done], frames[done - 1]); }
    if (over && head >= frames.length - 1 && !held) {
      endWait += dt;
      if (endWait > (replayed ? 3 : 0.6) && !paused) { endWait = -1e9; newFight(); }
    } else endWait = 0;
  }
  const ended = result && head >= result.tick;
  if (ended && said !== result) {
    said = result;
    if (counted !== result && result.winner) score[result.winner]++;      // once, however often it is watched
    counted = result;
    if (!held) announce(result.winner ?? "draw", unhurt(result) ? "flawless" : undefined);
  }
  if (frames.length && head < 50 && !ended && !held && opened !== frames && announce("fight")) opened = frames;
  sparks.step(sdt);
  flash.intensity *= Math.exp(-14 * dt);
  moveCamera(dt);
  sky.position.copy(camera.position);
  renderer.setRenderTarget(post.rt);
  renderer.render(scene, camera);
  post.render(renderer);
  pace(dt);
  if (showHud) showReel(dt);

  const cur = frames[Math.floor(head)];
  const tick = ended ? result.tick : head;
  hud.draw({
    show: showHud, lift, cuts: [0, 1].map((r) => (cur ? cur.subarray(CUTS + r * 10, CUTS + r * 10 + 10) : new Float32Array(10))), time: tick / 60, paused, speed,
    red: [names[0], `WINS ${score.red}`], blue: [names[1], `WINS ${score.blue}`],
    count: cur ? [0, 1].map((r) => (ended || cur[DOWN + r] < 0.5 ? 0 : Math.ceil(M.down_seconds - cur[DOWN + r]))) : [0, 0],
    call: !ended && callout && head < callout.until ? callout : null,
    big: notice ? "" : ended ? (result.winner ? `${result.winner} WINS` : "DRAW") : frames.length && head < 50 ? "FIGHT!" : "",
    bigColor: ended ? { red: "#ff5038", blue: "#7098ff" }[result.winner] ?? "#e8a030" : "#e8a030",
    sub: ended ? (result.reason === "knockdown" && result.legs ? "CUT OFF AT THE LEGS" : HOW[result.reason]) : "",
    hintLow: touching,          // the buttons sit at the top on phones
    hint: notice || (!showHud ? "" : !auto ? "O - BACK TO CHASE VIEW" : !spin ? "" : touching ? "DRAG TO LOOK - PINCH TO ZOOM" : "CLICK TO FLY - WASD AND MOUSE - M MENU - I INFO"),
  });
}
await loadState();
fetch("data/winrates.json", { method: "HEAD" }).then((r) => document.querySelectorAll(".forRates").forEach((e) => (e.hidden = !r.ok)));      // only once there are results
newFight();
requestAnimationFrame(loop);
window.__game = { camera, get backend() { return backend; }, get result() { return result; }, get auto() { return auto; }, get orbit() { return { orbit, elev, zoom, spin }; }, get frames() { return frames; }, get head() { return head; }, get over() { return over; }, get score() { return score; }, get span() { return span; }, get paused() { return paused; }, seek, pick, newFight };

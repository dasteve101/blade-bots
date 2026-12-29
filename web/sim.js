// Browser port of combat/sim.py and the rules/observations in combat/env.py for a
// single fight. The robot itself (masses, joints, contacts) comes from model.json,
// which Python writes, so only the solver is duplicated. tests/check_port.mjs
// compares this file with the Python version tick by tick.
//
// Vectors are plain [x,y,z] arrays and quaternions are [w,x,y,z].

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mul = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const mad = (a, b, k) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const qmul = (a, b) => [
  a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
  a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
  a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
  a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]];
const qconj = (q) => [q[0], -q[1], -q[2], -q[3]];
function qrot(q, v) {
  const u = [q[1], q[2], q[3]], t = mul(cross(u, v), 2), c = cross(u, t);
  return [v[0] + q[0] * t[0] + c[0], v[1] + q[0] * t[1] + c[1], v[2] + q[0] * t[2] + c[2]];
}
function qnorm(q) {
  const l = 1 / Math.sqrt(Math.max(1e-12, q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]));
  return [q[0] * l, q[1] * l, q[2] * l, q[3] * l];
}
const qvec2 = (q) => { const s = q[0] < 0 ? -2 : 2; return [q[1] * s, q[2] * s, q[3] * s]; };
function rotvec(q) {
  const s = q[0] < 0 ? -1 : 1, v = [q[1] * s, q[2] * s, q[3] * s];
  const n = Math.sqrt(Math.max(1e-12, dot(v, v)));
  return mul(v, (2 * Math.atan2(n, q[0] * s)) / n);
}
function qexp(r) {
  const a = Math.sqrt(Math.max(1e-12, dot(r, r))), k = Math.sin(a / 2) / a;
  return [Math.cos(a / 2), r[0] * k, r[1] * k, r[2] * k];
}
function qapply(q, d) {
  const p = qmul([0, d[0], d[1], d[2]], q);
  return qnorm([q[0] + p[0] / 2, q[1] + p[1] / 2, q[2] + p[2] / 2, q[3] + p[3] / 2]);
}
function qmat([w, x, y, z]) {
  return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)];
}
// symmetric matrices: [xx, xy, xz, yy, yz, zz]
const symMul = (S, v) => [S[0] * v[0] + S[1] * v[1] + S[2] * v[2], S[1] * v[0] + S[3] * v[1] + S[4] * v[2], S[2] * v[0] + S[4] * v[1] + S[5] * v[2]];
const symAdd = (A, B) => A.map((v, i) => v + B[i]);
function symFrom(R, d) {
  const e = (i, j) => R[i * 3] * d[0] * R[j * 3] + R[i * 3 + 1] * d[1] * R[j * 3 + 1] + R[i * 3 + 2] * d[2] * R[j * 3 + 2];
  return [e(0, 0), e(0, 1), e(0, 2), e(1, 1), e(1, 2), e(2, 2)];
}
function symSolve([a, b, c, d, e, f], v) {
  const A = d * f - e * e, B = c * e - b * f, C = b * e - c * d, det = a * A + b * B + c * C;
  return mul(symMul([A, B, C, a * f - c * c, b * c - a * e, a * d - b * b], v), 1 / det);
}
function congruence(S, k0, k1, k2) {
  const s0 = symMul(S, k0), s1 = symMul(S, k1), s2 = symMul(S, k2);
  return [dot(k0, s0), dot(k0, s1), dot(k0, s2), dot(k1, s1), dot(k1, s2), dot(k2, s2)];
}
const symConj = (S, R) => congruence(S, [R[0], R[3], R[6]], [R[1], R[4], R[7]], [R[2], R[5], R[8]]);
const symSkew = (S, [x, y, z]) => congruence(S, [0, -z, y], [z, 0, -x], [-y, x, 0]);

function segSeg(p1, q1, p2, q2) {
  const d1 = sub(q1, p1), d2 = sub(q2, p2), r = sub(p1, p2);
  const a = Math.max(1e-8, dot(d1, d1)), e = Math.max(1e-8, dot(d2, d2));
  const f = dot(d2, r), c = dot(d1, r), b = dot(d1, d2);
  let s = clamp((b * f - c * e) / Math.max(1e-8, a * e - b * b), 0, 1);
  const t = clamp((b * s + f) / e, 0, 1);
  s = clamp((b * t - c) / a, 0, 1);
  return [mad(p1, d1, s), mad(p2, d2, t)];
}

// Two lines: which way and how far b passes a, where along each, and their common normal.
function crossing([a0, a1], [b0, b1]) {
  const a = sub(a1, a0), b = sub(b1, b0), r = sub(b0, a0), c = cross(a, b), cc = Math.max(1e-8, dot(c, c)), l = Math.sqrt(cc);
  return [dot(r, c) / l, dot(cross(r, b), c) / cc, dot(cross(r, a), c) / cc, mul(c, 1 / l)];
}

// frame layout: 20 body poses, 2 head poses, 20 cuts, 4 hits, blade clash, seconds down, 4 stab flags, 4 taps, 8 ankle angles
export const FRAME = 212, HEADS = 140, CUTS = 154, HITS = 174, CLASH = 190, DOWN = 194, STABS = 196, TAPS = 200, FEET = 204;

export class Fight {
  // facing: which robots always start roughly facing the other; the rest may start facing any way. arena: the disc's radius.
  // locked: which robots' feet are rigid, as they were for every fighter trained before there were ankles
  constructor(M, facing = [false, false], arena = M.arena, locked = [false, false]) {
    this.M = M;
    this.facing = facing;
    this.arena = arena;
    this.locked = locked;
    this.NB = M.com.length;
    const both = (a) => [...a, ...a];
    this.im = both(M.mass.map((m) => 1 / m));
    this.I = both(M.inertia);
    this.iI = this.I.map((d) => d.map((v) => 1 / v));
    const off = (b, p) => sub(p, M.com[b]);
    this.joints = M.colors.flatMap((c) => [0, 1].flatMap((r) => c.map((j) => {
      const J = M.joints[j], o = r * this.NB;
      return { ...J, robot: r, j, a: J.parent + o, b: J.child + o, la: off(J.parent, J.anchor), lb: off(J.child, J.anchor) };
    })));
    this.ground = [0, 1].flatMap((r) => M.ground.map(([b, p, rad]) => ({ b: b + r * this.NB, p: off(b, p), rad })));
    this.caps = M.capsules.map(([b, p, q, rad, dmg]) => ({ b, p: off(b, p), q: off(b, q), rad, dmg }));
    for (const c of this.caps.slice(0, 2)) c.elbow = off(c.b, M.joints.find((J) => J.child === c.b).anchor);      // the blades swing about these
    this.metal = [0, 1, ...M.guards];                       // blades and guards: they ring, and nothing cuts them
    M.guards.forEach((i, k) => {                            // a round plate across its blade
      const { p, q } = this.caps[k], d = sub(q, p);
      this.caps[i].disc = M.guard[1];
      this.caps[i].face = mul(d, 1 / Math.sqrt(dot(d, d)));
    });
    this.free = M.joints.flatMap((J, j) => [0, 1, 2].filter((k) => J.hi[k] > J.lo[k]).map((k) => [j, k]));
    this.hub = M.ankle.shins.map((b, k) => off(b, M.ankle.at[k]));      // what the feet turn about, in their shins' frames
    this.moves = this.free.length + 4;                      // joint angles, then left roll, left pitch, right roll, right pitch
    this.partOf = M.cap_part;
    this.power = [1, 1];
    this.x = []; this.q = []; this.v = []; this.w = [];
    this.reset();
  }

  reset(noise = 0.6) {
    const M = this.M, R = Math.random, gauss = () => Math.sqrt(-2 * Math.log(1 - R())) * Math.cos(6.28318 * R());
    const gap = Math.min(3.5 + 2 * R(), 2 * (this.arena - 0.9)), ang = R() * 2 * Math.PI;
    const rad = (this.arena - 0.8 - gap / 2) * Math.sqrt(R()) * noise, th = R() * 2 * Math.PI;
    const start = [], turned = R() < M.turned;
    for (let r = 0; r < 2; r++) {
      const s = r ? 1 : -1, yaw = turned && !this.facing[r] ? R() * 2 * Math.PI : ang + r * Math.PI + noise * 0.5 * gauss(), qy = [Math.cos(yaw / 2), 0, 0, Math.sin(yaw / 2)];
      const at = [rad * Math.cos(th) + (s * Math.cos(ang) * gap) / 2, rad * Math.sin(th) + (s * Math.sin(ang) * gap) / 2, 0];
      const odd = R() < M.odd_show ? this.oddPose() : R() < M.tilted && !this.facing[r] ? this.tiltedStand() : null;
      const kick = [0, 0, 0].map(() => gauss() * 0.25 * noise);
      for (let b = 0; b < this.NB; b++) {
        const i = r * this.NB + b;
        this.x[i] = add(qrot(qy, odd ? odd.x[b] : M.stand_x[b]), at);
        this.q[i] = qmul(qy, odd ? odd.q[b] : M.stand_q[b]);
        this.v[i] = kick.slice(); this.w[i] = [0, 0, 0];
      }
      start[r] = [...(odd ? odd.t : this.free.map(([j, k]) => M.joints[j].def[k])), 0, 0, 0, 0];
    }
    this.cut = [0, 1].map(() => new Array(10).fill(0)); this.heads = [null, null]; this.sealed = false; this.cool = [[0, 0], [0, 0]]; this.down = [0, 0]; this.still = [0, 0]; this.going = this.x.map(() => [0, 0, 0]); this.foot = [[0, 0], [0, 0]];
    this.side = [0, 0, 0, 0];                               // which side of each other each pair of blades is on
    this.clear = [1, 1, 1, 1];                              // s since each blade last struck a body
    this.target = start;
    const feet = () => [0, 1].map(() => [[0, 0], [0, 0]]);
    this.bend = feet(); this.bendv = feet();                // robot, left or right, [roll, pitch]: how each foot is turned, and how fast
    this.turnCaps();
    this.power = [1, 1];
    this.t = 0;
  }

  // Tilted, twisted or lying down, just touching the floor (same recipe as training).
  // the guard stance leaning any way, on the edge of a foot
  tiltedStand() {
    const M = this.M, a = Math.random() * 2 * Math.PI, tilt = Math.random() * M.tilt_most;
    const root = qexp([Math.cos(a) * tilt, Math.sin(a) * tilt, 0]), x = M.stand_x.map((p) => qrot(root, p)), q = M.stand_q.map((u) => qmul(root, u));
    const feet = this.ground.slice(0, M.ground.length - M.loose.length);
    const low = Math.min(...feet.map((g) => add(x[g.b], qrot(q[g.b], g.p))[2] - g.rad));
    x.forEach((p) => (p[2] -= low));
    return { x, q, t: this.free.map(([j, k]) => M.joints[j].def[k]) };
  }

  oddPose() {
    const M = this.M, R = Math.random, loose = R(), t = this.actionToTarget([...this.free, 0, 0, 0, 0].map(() => (R() * 2 - 1) * loose)).slice(0, this.free.length);
    const rot = M.joints.map(() => [0, 0, 0]), a = R() * 2 * Math.PI, tilt = R() * Math.PI;
    this.free.forEach(([j, k], i) => (rot[j][k] = t[i]));
    const x = [[0, 0, 0]], q = [qexp([Math.cos(a) * tilt, Math.sin(a) * tilt, 0])];
    M.joints.forEach((J, j) => {
      q[J.child] = qmul(q[J.parent], qexp(rot[j]));
      x[J.child] = sub(add(x[J.parent], qrot(q[J.parent], sub(J.anchor, M.com[J.parent]))), qrot(q[J.child], sub(J.anchor, M.com[J.child])));
    });
    const low = Math.min(...this.ground.slice(0, M.ground.length - M.loose.length).map((g) => add(x[g.b], qrot(q[g.b], g.p))[2] - g.rad));
    return { x: x.map((p) => [p[0], p[1], p[2] + 0.02 - low]), q, t };
  }

  actionToTarget(a) {
    const A = this.M.ankle, go = (i, mid, lo, hi) => { const v = clamp(a[i], -1, 1); return mid + v * (v > 0 ? hi - mid : mid - lo); };
    return [...this.free.map(([j, k], i) => { const J = this.M.joints[j]; return go(i, J.def[k], J.lo[k], J.hi[k]); }),
      ...[0, 1, 0, 1].map((e, i) => go(this.free.length + i, 0, A.lo[e], A.hi[e]))];
  }

  // A point of the left (k = 0) or right foot, in its shin's frame, once the foot has turned: roll, then pitch.
  turned(p, k, [roll, pitch]) {
    const l = sub(p, this.hub[k]), cr = Math.cos(roll), sr = Math.sin(roll), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const y = cr * l[1] - sr * l[2], z = sr * l[1] + cr * l[2];
    return add([cp * l[0] + sp * z, y, cp * z - sp * l[0]], this.hub[k]);
  }
  // both ends of every shape in its body's frame; the last two are the feet
  turnCaps() {
    const n = this.caps.length - 2;
    this.shape = this.bend.map((feet) => this.caps.map((c, i) => (i < n ? [c.p, c.q] : [this.turned(c.p, i - n, feet[i - n]), this.turned(c.q, i - n, feet[i - n])])));
  }

  // 1 for each body no longer connected to the trunk
  gone(r) {
    const c = this.cut[r], g = new Array(10).fill(0);
    for (const up of [2, 4, 6, 8]) { g[up] = c[up] >= 1 ? 1 : 0; g[up + 1] = g[up] || c[up + 1] >= 1 ? 1 : 0; }
    return g;
  }

  // Is anything but the feet on the floor? Severed parts do not count.
  onFloor(r) {
    const ng = this.M.ground.length, gone = this.gone(r);
    return this.ground.slice(r * ng + 8, (r + 1) * ng - this.M.loose.length).some((g) => {
      if (gone[g.b % this.NB]) return false;
      const p = add(this.x[g.b], qrot(this.q[g.b], g.p));
      return p[2] - g.rad < 0.03 && p[2] > -0.25 && p[0] * p[0] + p[1] * p[1] < this.arena * this.arena;
    });
  }

  capWorld(i, r) {
    const b = this.caps[i].b + r * this.NB, [p, q] = this.shape[r][i];
    return [add(this.x[b], qrot(this.q[b], p)), add(this.x[b], qrot(this.q[b], q))];
  }

  // The pairs of shapes that may touch in this tick: [gap, shape, shape, robot of the first, robot of the second]
  pickPairs(gone) {
    const n = this.caps.length, all = [0, 1].map((r) => this.caps.map((c, i) => this.capWorld(i, r))), foes = [], own = [[], []], size = (i) => this.caps[i].rad + (this.caps[i].disc ?? 0);      // near enough for a guard here
    const at = (b, u) => add(this.v[b], cross(this.w[b], sub(u, this.x[b])));
    const look = (out, i, j, r, s) => {
      if (gone[r][this.caps[i].b] || gone[s][this.caps[j].b]) return;
      const [p, q] = segSeg(...all[r][i], ...all[s][j]), d = sub(p, q), dist = Math.sqrt(Math.max(1e-12, dot(d, d)));
      const closing = dot(sub(at(this.caps[j].b + s * this.NB, q), at(this.caps[i].b + r * this.NB, p)), d) / dist;      // closest within the tick, see sim.py
      out.push([dist - this.M.tick * Math.max(0, closing) - size(i) - size(j), i, j, r, s]);
    };
    for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i > 1 || j > 1) look(foes, i, j, 0, 1);
    for (const r of [0, 1]) for (const [i, j] of this.M.own_pairs) look(own[r], i, j, r, r);
    const blades = [0, 1, 2, 3].map((k) => [0, k >> 1, k & 1, 0, 1]);  // these can meet from far away within a tick
    const first = (out, k) => out.sort((a, b) => a[0] - b[0]).slice(0, k);
    return [...blades, ...first(foes, this.M.kpairs), ...first(own[0], this.M.own), ...first(own[1], this.M.own)];
  }

  // A guard is a round plate: what counts is the line on it from its middle toward the other shape. Here as if both shapes
  // were such lines, how they are now and were at the start of the step.
  plates(i, j, r, e, old, cur, q0) {
    const line = (k, rob, [c], [p0, p1]) => {
      const { b, disc, face } = this.caps[k], at = b + rob * this.NB;
      if (!disc) return null;
      const f = qrot(this.q[at], face), l = sub(p1, p0), s = clamp(dot(sub(c, p0), l) / Math.max(1e-8, dot(l, l)), 0, 1);
      let to = sub(mad(p0, l, s), c);
      to = mad(to, f, -dot(to, f));
      to = mul(to, disc / Math.sqrt(Math.max(1e-12, dot(to, to))));
      return [to, qrot(q0[at], qrot(qconj(this.q[at]), to))];
    };
    const now = [cur[r][i], cur[e][j]], was = [old[r][i], old[e][j]], lines = [line(i, r, now[0], now[1]), line(j, e, now[1], now[0])];
    const out = ([p, q], l, k) => (l ? [p, add(q, l[k])] : [p, q]);
    return [now.map((s, k) => out(s, lines[k], 0)), was.map((s, k) => out(s, lines[k], 1))];
  }

  // Did shape i of robot r and shape j of robot e jump through each other or, for blades, are they still on the
  // wrong side? Then where they met, on each, and the direction back. See _substep in sim.py.
  passed(i, j, r, e, [oldA, oldB], [curA, curB]) {
    const steel = i < 2 && j < 2 && r !== e, k = i * 2 + j, [g0, s0, t0, c0] = crossing(oldA, oldB), [g1, s1, t1, c1] = crossing(curA, curB);
    let side = (steel && this.side[k]) || Math.sign(g0);
    const was = side * g0;
    if (dot(c0, c1) < 0) side = -side;
    const now = side * g1, part = was > 0 ? clamp(was / Math.max(1e-9, was - now), 0, 1) : 1;
    const sa = s0 + (s1 - s0) * part, sb = t0 + (t1 - t0) * part;
    const through = now < 0 && sa > 0 && sa < 1 && sb > 0 && sb < 1;
    if (steel) this.side[k] = through ? side : Math.sign(g1);
    const at = ([p, q], s) => mad(p, sub(q, p), s);
    return through && [at(curA, sa), at(curB, sb), mul(c1, -side)];
  }

  substep(rot, pairs, gone, ev) {
    const { M, x, q, v, w, im } = this, H = M.h, n = x.length, up = [0, 0, 1];
    const x0 = x.slice(), q0 = q.slice(), S = [], dth = [], shapes = () => [0, 1].map((r) => this.caps.map((c, i) => (used[r][i] ? this.capWorld(i, r) : null))), used = [{}, {}];
    for (const [, i, j, r, e] of pairs) used[r][i] = used[e][j] = true;
    const old = shapes();
    for (let i = 0; i < n; i++) {
      v[i] = [v[i][0], v[i][1], v[i][2] - M.grav * H];
      let wl = qrot(qconj(q[i]), w[i]);
      const I = this.I[i], g = cross(wl, [I[0] * wl[0], I[1] * wl[1], I[2] * wl[2]]);
      wl = wl.map((e, k) => e - H * this.iI[i][k] * g[k]);
      w[i] = qrot(q[i], wl);
      x[i] = mad(x[i], v[i], H);
      q[i] = qapply(q[i], mul(w[i], H));
      S[i] = symFrom(qmat(q[i]), this.iI[i]);
      dth[i] = [0, 0, 0];
    }

    // contacts between the robots, and of each with itself (Jacobi: gather first, then apply)
    const hits = [], cnt = new Array(n).fill(0), cur = shapes();
    for (const [, i, j, r, e] of pairs) {
      const foe = r !== e;
      if (gone[r][this.caps[i].b] || gone[e][this.caps[j].b]) { if (i < 2 && j < 2) this.side[i * 2 + j] = Math.sign(crossing(cur[0][i], cur[1][j])[0]); continue; }
      const [now, was] = this.plates(i, j, r, e, old, cur, q0), through = this.passed(i, j, r, e, was, now);
      let [pa, pb] = segSeg(...now[0], ...now[1]);
      const A = this.caps[i], B = this.caps[j], a = A.b + r * this.NB, b = B.b + e * this.NB;
      const d = sub(pa, pb), dist = Math.sqrt(Math.max(1e-10, dot(d, d)));
      let depth = A.rad + B.rad - dist, nrm = mul(d, 1 / dist);
      if (through) { [pa, pb, nrm] = through; depth = A.rad + B.rad - dot(sub(pa, pb), nrm); }
      if (depth <= 0) continue;
      cnt[a]++; cnt[b]++;
      const ra = sub(pa, x[a]), rb = sub(pb, x[b]);
      const rel = sub(add(v[a], cross(w[a], ra)), add(v[b], cross(w[b], rb))), speed = Math.sqrt(dot(rel, rel));
      const resp = (u) => { const ca = cross(ra, u), cb = cross(rb, u); return im[a] + im[b] + dot(ca, symMul(S[a], ca)) + dot(cb, symMul(S[b], cb)); };
      // what comes in is stopped dead, and overlap left over is undone at up to 6 m/s
      const lam = Math.min(depth, (foe ? 6 : M.own_out) * H + Math.max(0, -dot(rel, nrm) * H)) / resp(nrm), slip = mad(rel, nrm, -dot(rel, nrm));
      const sl = Math.sqrt(Math.max(1e-12, dot(slip, slip))), td = mul(slip, 1 / sl);
      const lt = Math.min((sl * H) / resp(td), M.mu_body * lam);
      hits.push({ a, b, ra, rb, P: mad(mul(nrm, lam), td, -lt), whole: through || i < 2 || j < 2 });
      if (!foe) continue;                                   // a robot never cuts itself
      const ab = i < 2, bb = j < 2;
      if (this.metal.includes(i) && this.metal.includes(j)) {
        if (speed > ev.clash) { ev.clash = speed; ev.clashPos = pa; }
      } else if (ab || bb) {
        // weight behind the blow: how fast the attacker's chest carries the blade along its path
        const chest = ab ? 1 : this.NB + 1, push = dot(add(v[chest], cross(w[chest], sub(ab ? pa : pb, x0[chest]))), rel) * (ab ? 1 : -1) / Math.max(1e-6, speed);
        const weight = Math.min(M.weight[2], M.weight[0] + M.weight[1] * Math.max(0, push));
        const slot = ab ? i : 2 + j, part = this.partOf[ab ? j : i];
        // a stab: near the point, moving mostly along the blade
        const [blade, body, at] = ab ? [A, a, pa] : [B, b, pb], ax = sub(blade.q, blade.p), dir = qrot(q[body], mul(ax, 1 / Math.sqrt(dot(ax, ax))));
        // a slash cuts by its energy; see BEHIND in sim.py for the mass behind each point of the blade
        const arm = sub(sub(at, x[body]), qrot(q[body], blade.elbow)), behind = 1 / (M.behind[0] * Math.max(0.01, dot(arm, arm)) ** 1.2 + M.behind[1]);
        const slash = Math.min(M.joule * 0.5 * behind * Math.max(0, speed * speed - M.hit_speed ** 2), M.slash_most) * weight;
        const along = dot(rel, dir) * (ab ? 1 : -1), miss = sub(sub(at, x[body]), qrot(q[body], blade.q)), [gain, most] = part <= 1 ? M.stab.core : M.stab.limb;
        const stab = dot(miss, miss) < M.stab.tip ** 2 && along > M.stab.line * speed ? Math.min(Math.max(0, along - M.stab.speed) * gain * weight, most) : 0;
        const s = Math.max(slash * Math.max(A.dmg, B.dmg), stab);
        if (s > ev.best[slot]) { ev.stab[slot] = +(stab > slash); ev.best[slot] = s; ev.pos[slot] = pa; ev.part[slot] = part; ev.body[slot] = ab ? b : a; }
      }
    }
    for (const { a, b, ra, rb, P, whole } of hits) {
      const p = whole ? P : mul(P, 1 / Math.max(cnt[a], cnt[b]));      // a jump is undone, and a blade stopped, in full
      x[a] = mad(x[a], p, im[a]); x[b] = mad(x[b], p, -im[b]);
      dth[a] = add(dth[a], symMul(S[a], cross(ra, p)));
      dth[b] = sub(dth[b], symMul(S[b], cross(rb, p)));
    }

    // Feet have no mass, so the ankle's motor only turns the foot by itself here, and gives way to the floor below. See sim.py.
    const gs = [], gc = new Array(n).fill(0), ng = M.ground.length, A = M.ankle, feet = [];
    for (const rob of [0, 1]) for (const k of [0, 1]) {
      const shin = A.shins[k], b = shin + rob * this.NB, was = this.bend[rob][k], goal = this.target[rob].slice(this.free.length + 2 * k), free = !this.locked[rob];
      const f = this.power[rob] * (gone[rob][shin] ? M.limp : 1) * (1 - M.hurt * this.cut[rob][shin]), dead = f < M.dead, now = [0, 0], give = [0, 0], tau = [0, 0];
      for (const e of [0, 1]) {
        const kp = (dead ? 0 : A.kp[e] * f) * H * H, kd = A.kd[e] * (dead ? M.drag : 1) * H;
        if (free) now[e] = clamp(was[e] + clamp(((goal[e] - was[e]) * kp) / (kp + kd), -A.most * H, A.most * H), A.lo[e], A.hi[e]);
        if (free && now[e] >= A.lo[e] + 1e-3 && now[e] <= A.hi[e] - 1e-3) give[e] = 1 / (kp + kd);     // rigid at the end of its range
        tau[e] = A.tau[e] * (dead ? M.drag : f) * H * H;
      }
      const hub = add(x[b], qrot(q[b], this.hub[k])), axes = [qrot(q[b], [Math.cos(now[1]), 0, -Math.sin(now[1])]), qrot(q[b], [0, 1, 0])];
      const turn = (p) => axes.map((a) => cross(a, sub(p, hub)));        // how a point moves as the foot rolls and pitches
      const corners = [0, 1, 2, 3].map((c) => { const at = this.ground[rob * ng + 4 * k + c].p, p = add(x[b], qrot(q[b], this.turned(at, k, now))); return { at, p, turn: turn(p) }; });
      // a foot grips worse on its edge unless it is limp, see EDGE in sim.py
      const near = corners.reduce((s, { p }) => s + (p[0] * p[0] + p[1] * p[1] < this.arena * this.arena && p[2] > -0.25 ? clamp(2 - p[2] / M.edge[2], 0, 1) : 0), 0);
      const mu = M.mu_ground * (dead ? 1 : clamp(M.edge[0] + M.edge[1] * (near - 1), M.edge[0], 1));
      feet.push({ rob, k, was, now, give, tau, free, corners, mu, down: [] });
    }
    // Contacts with the floor, also Jacobi
    this.ground.forEach((g, gi) => {
      const rob = gi >= ng ? 1 : 0, k = gi % ng, loose = k - (ng - M.loose.length);
      const steel = M.tips.includes(k);          // blades always meet the floor
      if ((loose >= 0 && !steel && !gone[rob][M.loose[loose]]) || (this.over[rob] && !gone[rob][g.b % this.NB])) return;
      const b = g.b, F = k < 8 ? feet[rob * 2 + (k >> 2)] : null, corner = F?.corners[k & 3], arm = F ? sub(corner.p, x[b]) : qrot(q[b], g.p), p = F ? corner.p : add(x[b], arm), depth = g.rad - p[2];
      const soft = (u) => (F ? F.give[0] * dot(corner.turn[0], u) ** 2 + F.give[1] * dot(corner.turn[1], u) ** 2 : 0);
      const c = x[b], inside = this.arena - Math.hypot(p[0], p[1]);        // from under the rim nothing is pulled up, see sim.py
      if (depth <= 0 || inside <= Math.max(0, -p[2]) || (c[2] <= 0 && inside <= M.rim) || (steel ? Math.hypot(c[0], c[1]) >= this.arena : p[2] <= -0.25)) return;
      gc[b]++;
      if (k < 8) ev.foot[rob][k >> 2] = 1;
      const r = [arm[0], arm[1], arm[2] - g.rad], rn = cross(r, up);
      const prev = add(x0[b], qrot(q0[b], F ? this.turned(g.p, F.k, F.was) : g.p)), mv = sub(p, prev), mu = F?.mu ?? M.mu_ground * (steel ? M.blade_grip : 1);
      const ln = Math.min(depth, Math.max(0, M.lift[+(inside <= M.rim)] * H - mv[2])) / (im[b] + dot(rn, symMul(S[b], rn)) + soft(up));
      mv[2] = 0;
      const ml = Math.sqrt(Math.max(1e-14, dot(mv, mv))), td = mul(mv, 1 / ml), rt = cross(r, td);
      const lt = Math.min(ml / (im[b] + dot(rt, symMul(S[b], rt)) + soft(td)), mu * ln);
      gs.push({ b, r, ln, prev, mu, p: g.p, rad: g.rad, held: mul(td, -lt), P: [-lt * td[0], -lt * td[1], ln - lt * td[2]] });
      F?.down.push({ g: gs.at(-1), depth, turn: corner.turn });
    });
    // the floor's torque turns each foot; past the motor's strength the ankle holds no more, and the foot gives way
    for (const F of feet) {
      const twist = [0, 1].map((e) => F.down.reduce((s, d) => s + dot(d.turn[e], d.g.P) / gc[d.g.b], 0));
      const keep = twist.map((t, e) => (F.give[e] > 0 ? Math.min(1, F.tau[e] / Math.max(1e-12, Math.abs(t))) : 1)), held = Math.min(...keep);
      const bend = F.now.map((v, e) => {
        const weak = keep[e] <= held + 1e-6 && keep[e] < 1, sunk = weak ? F.down.reduce((s, d) => s + d.turn[e][2] * d.depth * (1 - held), 0) : 0;
        return F.free ? clamp(v + F.give[e] * twist[e] * held + sunk / Math.max(1e-4, F.corners.reduce((s, c) => s + c.turn[e][2] ** 2, 0)), A.lo[e], A.hi[e]) : 0;
      });
      this.bend[F.rob][F.k] = bend;
      for (const { g } of F.down) { g.P = mul(g.P, held); g.ln *= held; g.held = mul(g.held, held); g.p = this.turned(g.p, F.k, bend); }
    }
    for (const { b, r, P } of gs) {
      const p = mul(P, 1 / gc[b]);
      x[b] = mad(x[b], p, im[b]);
      dth[b] = add(dth[b], symMul(S[b], cross(r, p)));
    }
    for (let i = 0; i < n; i++) q[i] = qapply(q[i], dth[i]);

    // joints, colour by colour (no body repeats inside a colour)
    for (const J of this.joints) {
      const { a, b } = J, Sa = S[a], Sb = S[b], f = this.power[J.robot] * (gone[J.robot][J.child] ? M.limp : 1) * (1 - M.hurt * this.cut[J.robot][J.j + 1]), on = this.cut[J.robot][J.j + 1] < 1;
      if (!on) continue;
      const rq = qmul(qconj(q[a]), q[b]), rq0 = qmul(qconj(q0[a]), q0[b]), rv = rotvec(rq);
      const want = rot[J.robot][J.j], tgt = [], kp = [], kd = [], tau = [];
      for (let k = 0; k < 3; k++) {
        const lim = clamp(rv[k], J.lo[k], J.hi[k]), out = Math.abs(rv[k] - lim) > 1e-6;
        tgt[k] = out ? lim : want[k];
        const dead = f < M.dead;                              // not driven, it only drags like a stiff hinge
        kp[k] = (out ? 4000 : dead ? 0 : J.kp * f) * H * H;
        kd[k] = (out ? (dead ? 100 : 20) : J.kd) * H;
        tau[k] = (out ? 1500 : J.tau * (dead ? M.drag : f)) * H * H;
      }
      const err = qvec2(qmul(rq, qconj(qexp(tgt)))), dq = qvec2(qmul(rq, qconj(rq0)));
      const R = qmat(q[a]), W = symConj(symAdd(Sa, Sb), R), rhs = [];
      for (let k = 0; k < 3; k++) {
        const g = 1 / (kp[k] + kd[k]);
        W[[0, 3, 5][k]] += g;
        rhs[k] = -(kp[k] * err[k] + kd[k] * dq[k]) * g;
      }
      const l = symSolve(W, rhs).map((e, k) => clamp(e, -tau[k], tau[k]));
      const lw = [0, 3, 6].map((o) => R[o] * l[0] + R[o + 1] * l[1] + R[o + 2] * l[2]);
      q[a] = qapply(q[a], mul(symMul(Sa, lw), -1));
      q[b] = qapply(q[b], symMul(Sb, lw));
      const ra = qrot(q[a], J.la), rb = qrot(q[b], J.lb), C = sub(add(x[b], rb), add(x[a], ra));
      const K = symAdd(symSkew(Sa, ra), symSkew(Sb, rb)), m = im[a] + im[b];
      K[0] += m; K[3] += m; K[5] += m;
      const P = mul(symSolve(K, C), -1);
      x[a] = mad(x[a], P, -im[a]); x[b] = mad(x[b], P, im[b]);
      q[a] = qapply(q[a], mul(symMul(Sa, cross(ra, P)), -1));
      q[b] = qapply(q[b], symMul(Sb, cross(rb, P)));
    }

    // the joints have just dragged the feet along, so grip again with what is left of the same grip
    for (let k = 0; k < M.grips; k++) {
      for (const g of gs) {
        const b = g.b, r = qrot(q[b], g.p), mv = sub(add(x[b], r), g.prev);
        mv[2] = 0; r[2] -= g.rad;
        const ml = Math.sqrt(Math.max(1e-14, dot(mv, mv))), td = mul(mv, 1 / ml), rt = cross(r, td);
        const want = mad(g.held, td, -ml / (im[b] + dot(rt, symMul(S[b], rt))));
        const most = Math.min(1, (g.mu * g.ln) / Math.sqrt(Math.max(1e-20, dot(want, want)))), held = mul(want, most);
        g.P = mul(sub(held, g.held), 1 / gc[b]);
        g.r = r; g.held = held;
      }
      for (let i = 0; i < n; i++) dth[i] = [0, 0, 0];
      for (const { b, r, P } of gs) {
        x[b] = mad(x[b], P, im[b]);
        dth[b] = add(dth[b], symMul(S[b], cross(r, P)));
      }
      for (let i = 0; i < n; i++) q[i] = qapply(q[i], dth[i]);
    }

    for (let i = 0; i < n; i++) {
      v[i] = sub(x[i], x0[i]).map((e) => clamp(e / H, -25, 25) * 0.9998);
      w[i] = qvec2(qmul(q[i], qconj(q0[i]))).map((e) => clamp(e / H, -45, 45) * 0.9995);
    }
  }

  // Advance 1/60 s toward the joint targets. Returns hits as [damage, x, y, z] by blade.
  tick(target) {
    const { M } = this;
    target = target.map((t, r) => t.map((v, i) => this.target[r][i] + M.smooth * (v - this.target[r][i])));
    this.target = target;
    const rot = target.map((t) => {
      const r = M.joints.map(() => [0, 0, 0]);
      this.free.forEach(([j, k], i) => (r[j][k] = t[i]));
      return r;
    });
    const ev = { best: [0, 0, 0, 0], pos: [0, 1, 2, 3].map(() => [0, 0, 0]), clash: 0, clashPos: [0, 0, 0], foot: [[0, 0], [0, 0]], part: [0, 0, 0, 0], body: [0, 0, 0, 0], stab: [0, 0, 0, 0], severed: [] };
    this.turnCaps();
    const gone = [this.gone(0), this.gone(1)], pairs = this.pickPairs(gone), was = this.bend.map((f) => f.slice());
    this.over = [0, 1].map((r) => this.x[r * this.NB]).map((h) => h[2] <= 0 && Math.hypot(h[0], h[1]) >= this.arena - M.rim);       // hips under the disc: gone over its edge
    for (let s = 0; s < M.substeps; s++) this.substep(rot, pairs, gone, ev);
    this.bendv = this.bend.map((f, r) => f.map((b, k) => b.map((v, e) => (v - was[r][k][e]) / M.tick)));
    this.foot = ev.foot.map((f, r) => f.map((v, k) => (gone[r][[7, 9][k]] ? 0 : v)));
    const T = M.tick, dmg = [0, 0, 0, 0];
    for (let s = 0; s < 4; s++) {
      const r = s >> 1, k = s & 1;
      if (this.cool[r][k] <= 0 && ev.best[s] > 0) {
        dmg[s] = ev.best[s] / M.tough[ev.part[s]];
        this.cool[r][k] = M.hit_cooldown;
      } else this.cool[r][k] = Math.max(0, this.cool[r][k] - T);
    }
    if (this.sealed) dmg.fill(0);                           // the fight is already decided
    const taps = ev.best.map((s, k) => {                    // fresh blows that cut nothing, to be seen and heard all the same
      const fresh = s > 0 && this.clear[k] > 0.15;
      this.clear[k] = s > 0 ? 0 : this.clear[k] + T;
      return fresh && dmg[k] <= 0 ? s : 0;
    });
    // a stab shoves its victim along the blade, and the attacker equally the other way
    dmg.forEach((d, s) => {
      if (d <= 0 || !ev.stab[s]) return;
      const c = this.caps[s & 1], arm = c.b + (s >> 1) * this.NB, far = ev.body[s], near = (s >> 1) * this.NB + 1, m = (b) => M.mass[b % this.NB];
      const ax = qrot(this.q[arm], sub(c.q, c.p)), push = mul(ax, ((ev.part[s] <= 1 ? M.stab.core : M.stab.limb)[2] * ev.best[s] * Math.min(1, m(far) / M.mass[1])) / Math.sqrt(dot(ax, ax)));
      this.v[far] = mad(this.v[far], push, 1 / m(far));
      this.v[near] = mad(this.v[near], push, -1 / m(near));
    });
    dmg.forEach((d, s) => {
      const r = 1 - (s >> 1), p = ev.part[s], was = this.cut[r][p];
      if (d <= 0) return;
      this.cut[r][p] = Math.min(1, was + d);
      if (was < 1 && was + d >= 1) {
        ev.severed.push({ robot: r, part: p });
        if (p === 0) this.dropHead(r, s >> 1);
      }
    });
    this.heads.forEach((h) => h && this.moveHead(h));
    for (let r = 0; r < 2; r++) {
      const floor = this.onFloor(r), off = gone[r];
      this.down[r] = floor ? this.down[r] + T : Math.max(0, this.down[r] - M.rise * T);
      // the count to losing starts again whenever it moves: a robot that wriggles has to be finished off
      let fastest = 0;
      for (let b = 0; b < this.NB; b++) {                      // each part's velocity, shaking averaged out
        const i = r * this.NB + b, u = (this.going[i] = mad(this.going[i], sub(this.v[i], this.going[i]), T / M.wriggle_time));
        if (!off[b]) fastest = Math.max(fastest, dot(u, u));
      }
      this.still[r] = floor && fastest < M.wriggle ** 2 ? this.still[r] + T : 0;
    }
    return { dmg, taps, stab: ev.stab.map((s, k) => (dmg[k] > 0 ? s : 0)), severed: ev.severed, pos: ev.pos, clash: ev.clash, clashPos: ev.clashPos };
  }

  // A severed head is only for show: it tumbles, bounces and rolls, and touches nothing.
  dropHead(r, by) {
    const b = r * this.NB + 1, away = sub(this.x[b], this.x[by * this.NB + 1]), l = Math.hypot(away[0], away[1]) || 1;
    this.heads[r] = { x: this.head(r), q: this.q[b].slice(), v: add(this.v[b], [away[0] / l * 1.2, away[1] / l * 1.2, 2.6]), w: [-away[1] / l * 7, away[0] / l * 7, 2] };
  }
  moveHead(h) {
    const T = this.M.tick, r = 0.11;
    h.v[2] -= this.M.grav * T;
    h.x = mad(h.x, h.v, T); h.q = qapply(h.q, mul(h.w, T));
    if (h.x[2] < r && h.x[2] > -0.3 && Math.hypot(h.x[0], h.x[1]) < this.arena) {
      h.x[2] = r;
      h.v = [h.v[0] * 0.93, h.v[1] * 0.93, h.v[2] < -0.6 ? -0.42 * h.v[2] : 0];
      h.w = [-h.v[1] / r, h.v[0] / r, h.w[2] * 0.9];         // roll along the floor
    }
  }

  head(r) { const b = r * this.NB + 1; return add(this.x[b], qrot(this.q[b], sub(this.M.head, this.M.com[1]))); }

  // Everything one robot sees, in its own heading frame. Order matches env.py.
  observe(me) {
    const { M, NB } = this, you = 1 - me, o = [], X = (r, b) => this.x[r * NB + b], Q = (r, b) => this.q[r * NB + b];
    const forward = (r) => qrot(Q(r, 0), [1, 0, 0]);
    // heading that also works lying down, see env.py
    const f = forward(me), side = qrot(Q(me, 0), [0, 1, 0]), hx = f[0] + side[1], hy = f[1] - side[0];
    const l = Math.sqrt(Math.max(1e-6, hx * hx + hy * hy)), c = hx / l, s = hy / l;
    const org = [X(me, 0)[0], X(me, 0)[1], 0];
    const vec = (p) => [c * p[0] + s * p[1], -s * p[0] + c * p[1], p[2]], loc = (p) => vec(sub(p, org));
    const put = (p, k = 1, lim = 1e9) => { for (const e of p) o.push(clamp(e * k, -lim, lim)); };
    const each = (fn) => { for (let b = 0; b < NB; b++) fn(b); };
    const edge = (r) => clamp(this.arena - Math.sqrt(Math.max(1e-8, X(r, 0)[0] ** 2 + X(r, 0)[1] ** 2)), -1, 2);
    const blade = (r, i, end) => this.capWorld(i, r)[end];
    // severed parts vanish from view
    const gone = [this.gone(0), this.gone(1)], has = (r, b, p) => (gone[r][b] ? [0, 0, 0] : p);
    each((b) => put(has(me, b, loc(X(me, b)))));
    each((b) => put(has(me, b, vec(this.v[me * NB + b])), 0.2));
    for (const J of M.joints) put(has(me, J.child, qvec2(qmul(qconj(Q(me, J.parent)), Q(me, J.child)))));
    for (const J of M.joints) put(has(me, J.child, qrot(qconj(Q(me, J.parent)), sub(this.w[me * NB + J.child], this.w[me * NB + J.parent]))), 0.1);
    put(vec(qrot(Q(me, 0), [0, 0, 1]))); put(vec(qrot(Q(me, 1), [0, 0, 1]))); put(vec(this.w[me * NB]), 0.2);
    put(has(me, 3, loc(blade(me, 0, 1)))); put(has(me, 5, loc(blade(me, 1, 1))));
    each((b) => put(has(you, b, loc(X(you, b))), 1, 6));
    each((b) => put(has(you, b, vec(this.v[you * NB + b])), 0.2));
    for (const end of [0, 1]) for (const i of [0, 1]) put(has(you, [3, 5][i], loc(blade(you, i, end))), 1, 6);
    put(loc(this.head(you)), 1, 6); put(vec(forward(you)));
    const cen = vec(mul(org, -1));
    o.push(cen[0] / M.arena, cen[1] / M.arena, edge(me));
    put(this.cool[me], 2); put(this.cool[you], 2); put(this.foot[me]); put(this.foot[you]);
    put(this.target[me].slice(0, this.free.length));
    const d = loc(X(you, 0));
    o.push(X(me, 0)[2], Math.sqrt(clamp(dot(d, d), 1e-8, 36)), X(you, 0)[2], edge(you));
    put(this.cut[me]); put(this.cut[you]); put(gone[me].slice(2)); put(gone[you].slice(2));
    // how each blade's tip moves
    for (const r of [me, you]) for (const i of [0, 1]) {
      const b = [3, 5][i], k = r * NB + b;
      put(has(r, b, vec(add(this.v[k], cross(this.w[k], sub(blade(r, i, 1), this.x[k]))))), 0.2);
    }
    // added with the ankles, at the end so that older fighters still see what they learned to
    const on = M.ankle.shins.map((b) => (gone[me][b] ? 0 : 1)), feet = this.ground.slice(me * M.ground.length, me * M.ground.length + 8);
    this.bend[me].forEach((b, k) => put(b, on[k])); this.bendv[me].forEach((b, k) => put(b, 0.1 * on[k]));
    put(this.target[me].slice(this.free.length));
    feet.forEach((g, i) => { const k = i >> 2; o.push(5 * clamp(on[k] * add(this.x[g.b], qrot(this.q[g.b], this.turned(g.p, k, this.bend[me][k])))[2], -0.4, 0.4)); });
    o.push(this.t / M.even);                                // the time
    return Float32Array.from(o, (e) => clamp(e, -10, 10));
  }

  // Who has lost and why, using the same rules as training.
  judge(maxSeconds, downLimit) {
    const gone = [this.gone(0), this.gone(1)];
    const head = this.cut.map((c) => c[0] >= 1), half = this.cut.map((c) => c[1] >= 1), arms = gone.map((g) => g[3] && g[5]);
    const ring = [0, 1].map((r) => this.x[r * this.NB][2] < -0.6);
    const down = this.still.map((d, r) => d > downLimit && !ring[r]);
    const lost = [0, 1].map((r) => head[r] || half[r] || arms[r] || ring[r] || down[r]), any = (a) => a[0] || a[1];
    if (!any(lost)) return this.t >= maxSeconds ? { lost, winner: null, reason: "timeout" } : null;
    return { lost, winner: lost[0] && lost[1] ? null : lost[0] ? "blue" : "red", legs: lost.some((l, r) => l && (gone[r][7] || gone[r][9])),
      reason: any(head) ? "beheaded" : any(half) ? "halved" : any(arms) ? "disarmed" : any(ring) ? "ringout" : "knockdown" };
  }

  // Snapshot for playback.
  frame(ev) {
    const f = new Float32Array(FRAME);
    this.x.forEach((p, i) => { f.set(p, i * 7); f.set(this.q[i], i * 7 + 3); });
    for (const r of [0, 1]) {
      const h = this.heads[r];
      f.set(h ? h.x : this.head(r), HEADS + r * 7); f.set(h ? h.q : this.q[r * this.NB + 1], HEADS + r * 7 + 3);
      f.set(this.cut[r], CUTS + r * 10);
    }
    ev.dmg.forEach((d, s) => f.set([d, ...ev.pos[s]], HITS + s * 4));
    f.set([ev.clash, ...ev.clashPos], CLASH);
    f.set(this.still, DOWN);
    f.set(ev.stab, STABS);
    f.set(ev.taps, TAPS);
    f.set(this.bend.flat(2), FEET);
    return f;
  }
}

// The hand-written opponent. Same rule as Croucher in combat/scripted.py; its angles and balance come from model.json.
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const MASS = [10, 20, 2.5, 2.5, 2.5, 2.5, 7, 4.5, 7, 4.5];

// obs: what the robot sees, t: seconds into the fight -> action, like a brain's
export function croucher(M, free, obs, t) {
  const p = M.croucher, at = (b, k) => obs[3 * b + k], vel = (b, k) => 5 * obs[30 + 3 * b + k];
  const mean = (f) => MASS.reduce((s, m, b) => s + m * f(b), 0) / 63;
  const com = [0, 1].map((k) => mean((b) => at(b, k)) - (at(7, k) + at(9, k)) / 2), speed = [0, 1].map((k) => mean((b) => vel(b, k)));
  const tilt = [obs[114], obs[115]], rate = [5 * obs[121], -5 * obs[120]];
  const dot = (name, i, v) => v.reduce((s, x, j) => s + p[`${name}${i}${j}`] * x, 0);
  const fore = [com[0] - p.over, speed[0], tilt[0], rate[0]], side = [com[1], speed[1], tilt[1], rate[1]];
  const fix = [0, 1, 2].map((i) => dot("fore", i, fore)), lean = [0, 1, 2, 3].map((i) => dot("side", i, side));
  const turn = Math.atan2(obs[130], obs[129]), yaw = (obs[77] + obs[83]) / 2, out = [];
  for (let k = 0; k < M.chunk; k++) {
    const time = t + k * M.tick, q = [];
    let sway = 0;
    for (const [way, s, h] of [[1, 3, 11], [-1, 7, 15]]) {
      const cut = (time / p.beat + (way > 0 ? 0 : 0.5)) % 1 < p.duty, a = (n) => p[(cut ? "cut_" : "up_") + n];
      q[s] = way * a("x"); q[s + 1] = a("y"); q[s + 2] = way * a("z"); q[s + 3] = a("elbow");
      if (cut) sway -= way * p.twist;
      q[h] = way * p.spread + lean[0]; q[h + 1] = p.hip + fix[0] + way * lean[3];
      q[h + 2] = clamp(yaw - 0.5 * turn, -0.5, 0.5);
      q[h + 3] = p.knee + fix[2] + way * lean[2];
    }
    q[0] = lean[1]; q[1] = p.lean + fix[1]; q[2] = clamp(turn, -0.7, 0.7) + sway;
    free.forEach(([j, c], i) => {
      const J = M.joints[j], d = J.def[c], room = q[i] > d ? J.hi[c] - d : d - J.lo[c];
      out.push(clamp((q[i] - d) / Math.max(room, 1e-6), -1, 1));
    });
    out.push(0, 0, 0, 0);                                   // it keeps its ankles locked
  }
  return Float32Array.from(out);
}

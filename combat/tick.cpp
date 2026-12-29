// One tick of the physics for one fight: the SUBSTEPS of _substep() in sim.py, step for step the same, but as one program
// that keeps what it is working on close by instead of sending every small result through the graphics card's memory.
// kernel.py puts the tables and constants in front of this, and builds it for the GPU or, to check it, the processor.
struct V { float x, y, z; };
struct Q { float w, x, y, z; };
struct Sym { float xx, xy, xz, yy, yz, zz; };
struct Mat { float m[9]; };

FN float lo_(float a, float b) { return a < b ? a : b; }
FN float hi_(float a, float b) { return a > b ? a : b; }
FN float clip(float v, float a, float b) { return lo_(hi_(v, a), b); }
FN float sgn(float v) { return v > 0 ? 1.f : v < 0 ? -1.f : 0.f; }
FN V vec(const float *p) { return {p[0], p[1], p[2]}; }
FN V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN V operator*(V a, float s) { return {a.x * s, a.y * s, a.z * s}; }
FN float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
FN V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
FN Q qmul(Q a, Q b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
FN Q conj(Q q) { return {q.w, -q.x, -q.y, -q.z}; }
FN V rot(Q q, V v) { V u{q.x, q.y, q.z}, t = cross(u, v) * 2.f; return v + t * q.w + cross(u, t); }
FN V qvec2(Q q) { float s = q.w < 0 ? -2.f : 2.f; return {s * q.x, s * q.y, s * q.z}; }
FN V rotvec(Q q) {
  float s = q.w < 0 ? -1.f : 1.f; V v{q.x * s, q.y * s, q.z * s};
  float n = sqrtf(hi_(dot(v, v), 1e-12f));
  return v * (2.f * atan2f(n, q.w * s) / n);
}
FN Q qexp(V r) { float a = sqrtf(hi_(dot(r, r), 1e-12f)), s = sinf(a / 2) / a; return {cosf(a / 2), r.x * s, r.y * s, r.z * s}; }
FN Q qapply(Q q, V d) {
  Q e = qmul(Q{0, d.x, d.y, d.z}, q), r{q.w + .5f * e.w, q.x + .5f * e.x, q.y + .5f * e.y, q.z + .5f * e.z};
  float s = 1 / sqrtf(hi_(r.w * r.w + r.x * r.x + r.y * r.y + r.z * r.z, 1e-12f));
  return {r.w * s, r.x * s, r.y * s, r.z * s};
}
FN Mat qmat(Q q) {
  float w = q.w, x = q.x, y = q.y, z = q.z;
  return {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
           2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
}
FN Sym sym_from(const Mat &R, V d) {
  V a = vec(R.m), b = vec(R.m + 3), c = vec(R.m + 6), ad{a.x * d.x, a.y * d.y, a.z * d.z}, bd{b.x * d.x, b.y * d.y, b.z * d.z}, cd{c.x * d.x, c.y * d.y, c.z * d.z};
  return {dot(ad, a), dot(ad, b), dot(ad, c), dot(bd, b), dot(bd, c), dot(cd, c)};
}
FN V operator*(const Sym &S, V v) { return {S.xx * v.x + S.xy * v.y + S.xz * v.z, S.xy * v.x + S.yy * v.y + S.yz * v.z, S.xz * v.x + S.yz * v.y + S.zz * v.z}; }
FN Sym operator+(const Sym &a, const Sym &b) { return {a.xx + b.xx, a.xy + b.xy, a.xz + b.xz, a.yy + b.yy, a.yz + b.yz, a.zz + b.zz}; }
FN V solve(const Sym &s, V v) {
  float A = s.yy * s.zz - s.yz * s.yz, B = s.xz * s.yz - s.xy * s.zz, C = s.xy * s.yz - s.xz * s.yy, det = s.xx * A + s.xy * B + s.xz * C;
  V r = Sym{A, B, C, s.xx * s.zz - s.xz * s.xz, s.xy * s.xz - s.xx * s.yz, s.xx * s.yy - s.xy * s.xy} * v;
  return {r.x / det, r.y / det, r.z / det};
}
FN Sym conj_by(const Sym &S, const Mat &R) {                      // R^T S R
  V c0{R.m[0], R.m[3], R.m[6]}, c1{R.m[1], R.m[4], R.m[7]}, c2{R.m[2], R.m[5], R.m[8]}, s0 = S * c0, s1 = S * c1, s2 = S * c2;
  return {dot(c0, s0), dot(c0, s1), dot(c0, s2), dot(c1, s1), dot(c1, s2), dot(c2, s2)};
}
FN Sym skewed(const Sym &S, V r) {                                 // how a point at offset r yields to a force
  V k0{0, -r.z, r.y}, k1{r.z, 0, -r.x}, k2{-r.y, r.x, 0}, s0 = S * k0, s1 = S * k1, s2 = S * k2;
  return {dot(k0, s0), dot(k0, s1), dot(k0, s2), dot(k1, s1), dot(k1, s2), dot(k2, s2)};
}
FN void nearest(V p1, V q1, V p2, V q2, V &a, V &b) {              // closest points of two segments
  V d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  float aa = hi_(dot(d1, d1), 1e-8f), e = hi_(dot(d2, d2), 1e-8f), f = dot(d2, r), c = dot(d1, r), m = dot(d1, d2);
  float s = clip((m * f - c * e) / hi_(aa * e - m * m, 1e-8f), 0, 1), t = clip((m * s + f) / e, 0, 1);
  s = clip((m * t - c) / aa, 0, 1);
  a = p1 + d1 * s; b = p2 + d2 * t;
}
FN void crossing(V a0, V a1, V b0, V b1, float &g, float &s, float &t, V &c) {      // see crossing() in sim.py
  V a = a1 - a0, b = b1 - b0, r = b0 - a0; c = cross(a, b);
  float cc = hi_(dot(c, c), 1e-8f), l = sqrtf(cc);
  g = dot(r, c) / l; s = dot(cross(r, b), c) / cc; t = dot(cross(r, a), c) / cc; c = c * (1 / l);
}
FN V plate(V c, V face, float reach, V p, V q) {                   // the line on a round plate toward another shape, see _substep in sim.py
  V l = q - p, to = p + l * clip(dot(c - p, l) / hi_(dot(l, l), 1e-8f), 0, 1) - c; to = to - face * dot(to, face);
  return to * (reach / sqrtf(hi_(dot(to, to), 1e-12f)));
}
FN V turned(V p, V hub, float roll, float pitch) {                 // a point of a foot once it has turned, in its shin's frame
  V l = p - hub; float cr = cosf(roll), sr = sinf(roll), cp = cosf(pitch), sp = sinf(pitch), y = cr * l.y - sr * l.z, z = sr * l.y + cr * l.z;
  return V{cp * l.x + sp * z, y, cp * z - sp * l.x} + hub;
}
FN float out_(V p) { return sqrtf(hi_(p.x * p.x + p.y * p.y, 1e-12f)); }

struct Args {
  const float *x, *q, *v, *w, *arena, *qt, *att, *motor; const unsigned char *gon; const long long *pairs; const unsigned char *pon;
  const float *best, *bestp; const long long *bestc; const float *bests, *clash, *clashp, *kick, *side, *ca, *cb, *bend, *goal, *akp, *akd, *atau, *free;
  float *ox, *oq, *ov, *ow, *obest, *obestp; long long *obestc; float *obests, *oclash, *oclashp, *okick, *oside, *ofoot, *obend;
};
struct Push { V P, ra, rb; int a, b; bool whole; };
struct Down { V r, prev, P, held; float ln, mu, depth; int g; };

FN void fight(const Args &A, int n) {
  const int N2 = 2 * NB;
  V x[2 * NB], v[2 * NB], w[2 * NB], x0[2 * NB], dth[2 * NB]; Q q[2 * NB], q0[2 * NB]; Sym S[2 * NB];
  for (int b = 0; b < N2; b++) {
    const float *u = A.q + (n * N2 + b) * 4; int o = (n * N2 + b) * 3;
    x[b] = vec(A.x + o); v[b] = vec(A.v + o); w[b] = vec(A.w + o); q[b] = {u[0], u[1], u[2], u[3]};
  }
  float best[4], bests[4], side[4], bend[2][2][2], kick[2] = {A.kick[2 * n], A.kick[2 * n + 1]}, clash = A.clash[n], foot[2][2] = {{0, 0}, {0, 0}};
  V bestp[4], clashp = vec(A.clashp + 3 * n); long long bestc[4];
  for (int s = 0; s < 4; s++) { best[s] = A.best[4 * n + s]; bests[s] = A.bests[4 * n + s]; bestp[s] = vec(A.bestp + (4 * n + s) * 3); bestc[s] = A.bestc[4 * n + s]; side[s] = A.side[4 * n + s]; }
  for (int k = 0; k < 8; k++) bend[k >> 2][k >> 1 & 1][k & 1] = A.bend[8 * n + k];
  const float *ca = A.ca + n * 2 * NC * 3, *cb = A.cb + n * 2 * NC * 3, arena = A.arena[n];

  for (int sub = 0; sub < SUBSTEPS; sub++) {
    for (int b = 0; b < N2; b++) {
      x0[b] = x[b]; q0[b] = q[b]; dth[b] = {0, 0, 0};
      v[b].z -= GRAV * H;
      V I = vec(INERTIA + 3 * (b % NB)), iI{1 / I.x, 1 / I.y, 1 / I.z}, l = rot(conj(q[b]), w[b]), g = cross(l, V{I.x * l.x, I.y * l.y, I.z * l.z});
      l = l - V{iI.x * g.x, iI.y * g.y, iI.z * g.z} * H;
      w[b] = rot(q[b], l);
      x[b] = x[b] + v[b] * H;
      q[b] = qapply(q[b], w[b] * H);
      S[b] = sym_from(qmat(q[b]), iI);
    }

    // contacts between the robots, and of each with itself: all are worked out first, then all applied
    Push push[PAIRS]; int pushes = 0; float cnt[2 * NB];
    for (int b = 0; b < N2; b++) cnt[b] = 0;
    for (int k = 0; k < PAIRS; k++) {
      bool blades = k < 4, usable = A.pon[n * PAIRS + k];
      if (!usable && !blades) continue;
      int pr = (int)A.pairs[n * PAIRS + k], i = pr / NC, j = pr % NC, ra_ = ROB_A[k], rb_ = ROB_B[k], a = CBODY[i] + NB * ra_, b = CBODY[j] + NB * rb_;
      V ai = vec(ca + (ra_ * NC + i) * 3), aj = vec(cb + (ra_ * NC + i) * 3), bi = vec(ca + (rb_ * NC + j) * 3), bj = vec(cb + (rb_ * NC + j) * 3);
      V A0 = x[a] + rot(q[a], ai), A1 = x[a] + rot(q[a], aj), B0 = x[b] + rot(q[b], bi), B1 = x[b] + rot(q[b], bj), pa, pb, c0, c1;
      float g0, s0, t0, g1, s1, t1;
      if (DISC[i] > 0 || DISC[j] > 0) {                            // a guard
        V da{0, 0, 0}, db{0, 0, 0};
        if (DISC[i] > 0) da = plate(A0, rot(q[a], vec(CDIR + 3 * i)), DISC[i], B0, B1);
        if (DISC[j] > 0) db = plate(B0, rot(q[b], vec(CDIR + 3 * j)), DISC[j], A0, A1);
        A1 = A1 + da; B1 = B1 + db; aj = aj + rot(conj(q[a]), da); bj = bj + rot(conj(q[b]), db);
      }
      crossing(x0[a] + rot(q0[a], ai), x0[a] + rot(q0[a], aj), x0[b] + rot(q0[b], bi), x0[b] + rot(q0[b], bj), g0, s0, t0, c0);
      crossing(A0, A1, B0, B1, g1, s1, t1, c1);
      float sd = blades && side[k] != 0 ? side[k] : sgn(g0), was = sd * g0;
      if (dot(c0, c1) < 0) sd = -sd;
      float now = sd * g1, part = clip(was > 0 ? was / hi_(was - now, 1e-9f) : 1.f, 0, 1), sa = s0 + (s1 - s0) * part, sb = t0 + (t1 - t0) * part;
      bool through = now < 0 && sa > 0 && sa < 1 && sb > 0 && sb < 1 && usable;
      if (blades) side[k] = through ? sd : sgn(g1);
      if (!usable) continue;
      float thick = CRAD[i] + CRAD[j], depth; V nrm;
      if (through) { pa = A0 + (A1 - A0) * sa; pb = B0 + (B1 - B0) * sb; nrm = c1 * -sd; depth = thick - dot(pa - pb, nrm); }
      else { nearest(A0, A1, B0, B1, pa, pb); V d = pa - pb; float dist = sqrtf(hi_(dot(d, d), 1e-10f)); nrm = d * (1 / dist); depth = thick - dist; }
      if (!(depth > 0)) continue;
      V ra = pa - x[a], rb = pb - x[b], va = v[a] + cross(w[a], ra), vb = v[b] + cross(w[b], rb), rel = va - vb;
      float speed = sqrtf(hi_(dot(rel, rel), 1e-12f)), ma = 1 / MASS[a % NB], mb = 1 / MASS[b % NB]; bool foe = ra_ != rb_, ab = i < 2, bb = j < 2;
      auto resp = [&](V u) { V cu = cross(ra, u), cw = cross(rb, u); return ma + mb + dot(cu, S[a] * cu) + dot(cw, S[b] * cw); };
      float in = dot(rel, nrm), lam = lo_(depth, (foe ? 6.f : OWN_OUT) * H + hi_(-in * H, 0)) / resp(nrm);
      V slip = rel - nrm * in; float sl = sqrtf(hi_(dot(slip, slip), 1e-12f)); V td = slip * (1 / sl);
      float lt = lo_(sl * H / resp(td), MU_BODY * lam);
      push[pushes++] = {nrm * lam - td * lt, ra, rb, a, b, through || ab || bb};
      cnt[a] += 1; cnt[b] += 1;
      if (!foe) continue;                                          // a robot neither cuts nor kicks itself
      if (KICKER[i] && KICKABLE[j]) kick[0] = hi_(kick[0], -dot(va, nrm));
      if (KICKER[j] && KICKABLE[i]) kick[1] = hi_(kick[1], dot(vb, nrm));
      if (METAL[i] && METAL[j]) { if (speed > clash) { clash = speed; clashp = pa; } continue; }
      if (!ab && !bb) continue;
      int bl = ab ? i : j, vic = ab ? j : i, chest = ab ? 1 : NB + 1, body = ab ? a : b, slot = ab ? i : 2 + j; V at = ab ? pa : pb; float way = ab ? 1.f : -1.f;
      float carried = dot(v[chest] + cross(w[chest], at - x0[chest]), rel) * way / speed, weight = lo_(WEIGHT0 + WEIGHT1 * hi_(carried, 0), WEIGHT2);
      V arm = at - x[body] - rot(q[body], vec(ELBOW + 3 * bl)), off = at - x[body] - rot(q[body], vec(TIP + 3 * bl));
      float behind = 1 / (BEHIND0 * powf(hi_(dot(arm, arm), .01f), 1.2f) + BEHIND1);
      float slash = lo_(JOULE * .5f * behind * hi_(speed * speed - HIT_SPEED * HIT_SPEED, 0), SLASH_MOST) * weight, along = dot(rel, rot(q[body], vec(CDIR + 3 * bl))) * way;
      bool point = dot(off, off) < STAB_TIP * STAB_TIP && along > STAB_LINE * speed;
      float stab = point ? lo_(hi_(along - STAB_SPEED, 0) * STAB_GAIN[vic] * weight, STAB_MOST[vic]) : 0, score = hi_(slash * hi_(CDMG[i], CDMG[j]), stab);
      if (score > best[slot]) { best[slot] = score; bestp[slot] = pa; bestc[slot] = vic; bests[slot] = stab > slash; }
    }
    for (int k = 0; k < pushes; k++) {
      const Push &p = push[k]; V P = p.whole ? p.P : p.P * (1 / hi_(cnt[p.a], cnt[p.b]));
      x[p.a] = x[p.a] + P * (1 / MASS[p.a % NB]); x[p.b] = x[p.b] - P * (1 / MASS[p.b % NB]);
      dth[p.a] = dth[p.a] + S[p.a] * cross(p.ra, P); dth[p.b] = dth[p.b] - S[p.b] * cross(p.rb, P);
    }

    // feet, then everything that touches the floor
    Down down[2 * NG]; int downs = 0, first[2][2], last[2][2]; float give[2][2][2], was[2][2][2], sunk[2][2][4]; V turn[2][2][2][4];
    for (int b = 0; b < N2; b++) cnt[b] = 0;
    for (int r = 0; r < 2; r++) {
      float free = A.free[2 * n + r];
      for (int f = 0; f < 2; f++) {
        int b = SHIN[f] + NB * r; V hub = vec(ANKLE + 3 * f); float mu = 0; bool on[4], touch[4]; V p[4]; float inside[4];
        for (int e = 0; e < 2; e++) {
          int o = 8 * n + 4 * r + 2 * f + e; float kp = A.akp[o], kd = A.akd[o], u = bend[r][f][e]; was[r][f][e] = u;
          u = lo_(hi_(u + clip((A.goal[o] - u) * kp / (kp + kd), -TURN_MOST * H, TURN_MOST * H), ANKLE_LO[e]), ANKLE_HI[e]) * free;
          give[r][f][e] = (u < ANKLE_LO[e] + 1e-3f || u > ANKLE_HI[e] - 1e-3f ? 0.f : 1 / (kp + kd)) * free;
          bend[r][f][e] = u;
        }
        float pitch = bend[r][f][1]; V at = x[b] + rot(q[b], hub), ax = rot(q[b], V{cosf(pitch), 0, -sinf(pitch)}), ay = rot(q[b], V{0, 1, 0});
        for (int c = 0; c < 4; c++) {
          int g = 4 * f + c; V arm = rot(q[b], turned(vec(GLOC + 3 * g), hub, bend[r][f][0], pitch)); p[c] = x[b] + arm;
          turn[r][f][0][c] = cross(ax, p[c] - at); turn[r][f][1][c] = cross(ay, p[c] - at);
          inside[c] = arena - out_(p[c]);
          on[c] = inside[c] > 0 && inside[c] > -p[c].z && (x[b].z > 0 || inside[c] > RIM) && p[c].z > -.25f;
          float depth = GRAD[g] - p[c].z; touch[c] = on[c] && depth > 0 && A.gon[n * 2 * NG + r * NG + g];
          mu += on[c] ? clip(2 + depth / EDGE2, 0, 1) : 0; sunk[r][f][c] = touch[c] ? depth : 0;
          if (touch[c]) { cnt[b] += 1; }
        }
        mu = MU_GROUND * (A.akp[8 * n + 4 * r + 2 * f] > 0 ? clip(EDGE0 + EDGE1 * (mu - 1), EDGE0, 1) : 1.f);
        bool any = false; first[r][f] = downs;
        for (int c = 0; c < 4; c++) if (touch[c]) {
          any = true; int g = 4 * f + c; V arm = p[c] - x[b], prev = x0[b] + rot(q0[b], turned(vec(GLOC + 3 * g), hub, was[r][f][0], was[r][f][1])); arm.z -= GRAD[g];
          auto soft = [&](V u) { float s = 0; for (int e = 0; e < 2; e++) { float d = dot(turn[r][f][e][c], u); s += give[r][f][e] * d * d; } return s; };
          float im = 1 / MASS[SHIN[f]], most = hi_((inside[c] > RIM ? LIFT0 : LIFT1) * H + (prev.z - p[c].z), 0); V rn = cross(arm, V{0, 0, 1});
          float ln = lo_(sunk[r][f][c], most) / (im + dot(rn, S[b] * rn) + soft(V{0, 0, 1}));
          V mv = p[c] - prev; mv.z = 0; float ml = sqrtf(hi_(dot(mv, mv), 1e-14f)); V td = mv * (1 / ml), rt = cross(arm, td);
          float lt = lo_(ml / (im + dot(rt, S[b] * rt) + soft(td)), mu * ln);
          down[downs++] = {arm, prev, V{0, 0, ln} - td * lt, td * -lt, ln, mu, sunk[r][f][c], r * NG + g};
        }
        last[r][f] = downs; if (any) foot[r][f] += 1;
      }
      for (int g = 8; g < NG; g++) {
        if (!A.gon[n * 2 * NG + r * NG + g]) continue;
        int b = GBODY[g] + NB * r; V arm = rot(q[b], vec(GLOC + 3 * g)), p = x[b] + arm; float depth = GRAD[g] - p.z;
        if (!(depth > 0)) continue;
        float inside = arena - out_(p); bool steel = STEEL[g];
        if (!(inside > 0 && inside > -p.z && (x[b].z > 0 || inside > RIM) && (steel ? out_(x[b]) < arena : p.z > -.25f))) continue;
        V prev = x0[b] + rot(q0[b], vec(GLOC + 3 * g)); arm.z -= GRAD[g]; cnt[b] += 1;
        float im = 1 / MASS[b % NB], most = hi_((inside > RIM ? LIFT0 : LIFT1) * H + (prev.z - p.z), 0), mu = MU_GROUND * (steel ? BLADE_GRIP : 1.f); V rn = cross(arm, V{0, 0, 1});
        float ln = lo_(depth, most) / (im + dot(rn, S[b] * rn));
        V mv = p - prev; mv.z = 0; float ml = sqrtf(hi_(dot(mv, mv), 1e-14f)); V td = mv * (1 / ml), rt = cross(arm, td);
        float lt = lo_(ml / (im + dot(rt, S[b] * rt)), mu * ln);
        down[downs++] = {arm, prev, V{0, 0, ln} - td * lt, td * -lt, ln, mu, depth, r * NG + g};
      }
    }
    // the floor's torque about each ankle turns the foot; past the motor's strength it holds no more, and the foot gives way
    for (int r = 0; r < 2; r++) for (int f = 0; f < 2; f++) {
      float twist[2] = {0, 0}, keep[2], held = 1, share = 1 / hi_(cnt[SHIN[f] + NB * r], 1);
      for (int k = first[r][f]; k < last[r][f]; k++) for (int e = 0; e < 2; e++) twist[e] += dot(turn[r][f][e][down[k].g % NG - 4 * f], down[k].P * share);
      for (int e = 0; e < 2; e++) { keep[e] = give[r][f][e] > 0 ? lo_(A.atau[8 * n + 4 * r + 2 * f + e] / hi_(fabsf(twist[e]), 1e-12f), 1) : 1.f; held = lo_(held, keep[e]); }
      for (int e = 0; e < 2; e++) {
        float sum = 0, sq = 0;
        for (int c = 0; c < 4; c++) { float z = turn[r][f][e][c].z; sum += z * (sunk[r][f][c] * (1 - held)); sq += z * z; }
        float yielded = keep[e] <= held + 1e-6f && keep[e] < 1 ? sum / hi_(sq, 1e-4f) : 0;
        bend[r][f][e] = lo_(hi_(bend[r][f][e] + give[r][f][e] * twist[e] * held + yielded, ANKLE_LO[e]), ANKLE_HI[e]) * A.free[2 * n + r];
      }
      for (int k = first[r][f]; k < last[r][f]; k++) { down[k].P = down[k].P * held; down[k].ln *= held; down[k].held = down[k].held * held; }
    }
    for (int k = 0; k < downs; k++) {
      const Down &d = down[k]; int b = GBODY[d.g % NG] + NB * (d.g / NG); V P = d.P * (1 / cnt[b]);
      x[b] = x[b] + P * (1 / MASS[b % NB]); dth[b] = dth[b] + S[b] * cross(d.r, P);
    }
    for (int b = 0; b < N2; b++) q[b] = qapply(q[b], dth[b]);

    // joints, in an order in which no body comes up twice in a row
    for (int k = 0; k < NJ; k++) for (int r = 0; r < 2; r++) {
      int j = ORDER[k], a = JPAR[j] + NB * r, b = JCH[j] + NB * r, o = n * 2 * NJ + r * NJ + j;
      float att = A.att[o], power = A.motor[o]; bool dead = power < DEAD; Q rq = qmul(conj(q[a]), q[b]), rq0 = qmul(conj(q0[a]), q0[b]); V rv = rotvec(rq);
      const float *rvp = &rv.x; float tgt[3], kp[3], kd[3], tau[3];
      for (int e = 0; e < 3; e++) {
        float lim = lo_(hi_(rvp[e], JLO[3 * j + e]), JHI[3 * j + e]); bool over = fabsf(rvp[e] - lim) > 1e-6f;
        tgt[e] = over ? lim : A.qt[3 * o + e];
        kp[e] = (over ? 4000.f : dead ? 0.f : JKP[j] * power) * H * H; kd[e] = (over ? (dead ? 100.f : 20.f) : JKD[j]) * H; tau[e] = (over ? 1500.f : JTAU[j] * (dead ? DRAG : power)) * H * H;
      }
      V err = qvec2(qmul(rq, conj(qexp(vec(tgt))))), dq = qvec2(qmul(rq, conj(rq0))); Mat R = qmat(q[a]); Sym W = conj_by(S[a] + S[b], R);
      float g[3] = {1 / (kp[0] + kd[0]), 1 / (kp[1] + kd[1]), 1 / (kp[2] + kd[2])}; W.xx += g[0]; W.yy += g[1]; W.zz += g[2];
      V l = solve(W, V{-(kp[0] * err.x + kd[0] * dq.x) * g[0], -(kp[1] * err.y + kd[1] * dq.y) * g[1], -(kp[2] * err.z + kd[2] * dq.z) * g[2]});
      l = V{clip(l.x, -tau[0], tau[0]), clip(l.y, -tau[1], tau[1]), clip(l.z, -tau[2], tau[2])} * att;
      V lw{dot(vec(R.m), l), dot(vec(R.m + 3), l), dot(vec(R.m + 6), l)};
      Q qa = qapply(q[a], (S[a] * lw) * -1.f), qb = qapply(q[b], S[b] * lw);
      V ra = rot(qa, vec(JLA + 3 * j)), rb = rot(qb, vec(JLB + 3 * j)), C = x[b] + rb - x[a] - ra; Sym K = skewed(S[a], ra) + skewed(S[b], rb);
      float ma = 1 / MASS[JPAR[j]], mb = 1 / MASS[JCH[j]]; K.xx += ma + mb; K.yy += ma + mb; K.zz += ma + mb;
      V P = solve(K, C) * -att;
      x[a] = x[a] - P * ma; x[b] = x[b] + P * mb;
      q[a] = qapply(qa, (S[a] * cross(ra, P)) * -1.f); q[b] = qapply(qb, S[b] * cross(rb, P));
    }

    // the joints have just dragged the feet along, so grip again, with what is left of the same grip
    for (int k = 0; k < GRIPS; k++) {
      for (int b = 0; b < N2; b++) dth[b] = {0, 0, 0};
      V dx[2 * NB]; for (int b = 0; b < N2; b++) dx[b] = {0, 0, 0};
      for (int m = 0; m < downs; m++) {
        Down &d = down[m]; int g = d.g % NG, rb_ = d.g / NG, b = GBODY[g] + NB * rb_, f = g >> 2; V at = vec(GLOC + 3 * g);
        if (g < 8) at = turned(at, vec(ANKLE + 3 * f), bend[rb_][f][0], bend[rb_][f][1]);
        V r = rot(q[b], at), mv = x[b] + r - d.prev; mv.z = 0; r.z -= GRAD[g];
        float ml = sqrtf(hi_(dot(mv, mv), 1e-14f)), im = 1 / MASS[b % NB]; V td = mv * (1 / ml), rt = cross(r, td), want = d.held - td * (ml / (im + dot(rt, S[b] * rt)));
        want = want * lo_(d.mu * d.ln / sqrtf(hi_(dot(want, want), 1e-20f)), 1);
        V P = (want - d.held) * (1 / cnt[b]); d.held = want;
        dx[b] = dx[b] + P * im; dth[b] = dth[b] + S[b] * cross(r, P);
      }
      for (int b = 0; b < N2; b++) { x[b] = x[b] + dx[b]; q[b] = qapply(q[b], dth[b]); }
    }
    for (int b = 0; b < N2; b++) {
      V d = (x[b] - x0[b]) * (1 / H), t = qvec2(qmul(q[b], conj(q0[b]))) * (1 / H);
      v[b] = V{clip(d.x, -25, 25), clip(d.y, -25, 25), clip(d.z, -25, 25)} * .9998f; w[b] = V{clip(t.x, -45, 45), clip(t.y, -45, 45), clip(t.z, -45, 45)} * .9995f;
    }
  }

  for (int b = 0; b < N2; b++) {
    int o = (n * N2 + b) * 3, u = (n * N2 + b) * 4;
    A.ox[o] = x[b].x; A.ox[o + 1] = x[b].y; A.ox[o + 2] = x[b].z; A.ov[o] = v[b].x; A.ov[o + 1] = v[b].y; A.ov[o + 2] = v[b].z;
    A.ow[o] = w[b].x; A.ow[o + 1] = w[b].y; A.ow[o + 2] = w[b].z; A.oq[u] = q[b].w; A.oq[u + 1] = q[b].x; A.oq[u + 2] = q[b].y; A.oq[u + 3] = q[b].z;
  }
  for (int s = 0; s < 4; s++) {
    int o = 4 * n + s; A.obest[o] = best[s]; A.obests[o] = bests[s]; A.obestc[o] = bestc[s]; A.oside[o] = side[s]; A.ofoot[o] = foot[s >> 1][s & 1];
    A.obestp[3 * o] = bestp[s].x; A.obestp[3 * o + 1] = bestp[s].y; A.obestp[3 * o + 2] = bestp[s].z;
  }
  A.oclash[n] = clash; A.oclashp[3 * n] = clashp.x; A.oclashp[3 * n + 1] = clashp.y; A.oclashp[3 * n + 2] = clashp.z; A.okick[2 * n] = kick[0]; A.okick[2 * n + 1] = kick[1];
  for (int k = 0; k < 8; k++) A.obend[8 * n + k] = bend[k >> 2][k >> 1 & 1][k & 1];
}

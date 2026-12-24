// Costumes. Like the plain robots, their solid parts keep to the shapes the physics uses, so that what looks like a hit
// is one. Only soft bits stick out: hats, beards, hems and curled toes.
import * as THREE from "three";
import { pixels, shade, surface, tiling } from "./world.js";

function cloth(base, rough = 0.16) {
  const weave = tiling(16), fold = tiling(4);
  const mat = new THREE.MeshStandardMaterial({ ...surface(64, 64, (x, y) => {
    const w = weave(x / 4, y / 4), k = 0.86 + fold(x / 16, y / 16) * 0.24 + (w - 0.5) * rough + ((x + y) % 2) * 0.05;
    return [shade(base, k), 0.4 + w * 0.5, 0.9];
  }), bumpScale: 1.1, metalness: 0 });
  return mat;
}
const plain = (color, roughness = 0.6, metalness = 0) => new THREE.MeshStandardMaterial({ color, roughness, metalness });
// glowing twisted stripes for the groove of a blade, like a stick of rock
const candy = (a, b) => new THREE.MeshBasicMaterial({ map: pixels(32, 32, (x, y) => ((x + y) >> 3) % 2 ? a : b), color: new THREE.Color(1, 1, 1).multiplyScalar(1.1) });

// more shapes, on top of the kit's own
function tailor(kit) {
  const { put, ball } = kit;
  // a round tube along z; its radius is measured sideways, and squash makes it flatter front to back
  const drum = (b, mat, x, y, z0, z1, top, bottom, squash = 1) => {
    const m = put(b, new THREE.Mesh(new THREE.CylinderGeometry(top, bottom, z1 - z0, 14).rotateX(Math.PI / 2), mat), x, y, (z0 + z1) / 2);
    m.scale.x = squash;
    return m;
  };
  const hoop = (b, mat, x, y, z, r, thick, squash = 1) => {
    const m = put(b, new THREE.Mesh(new THREE.TorusGeometry(r, thick, 7, 18), mat), x, y, z);
    m.scale.x = squash;
    return m;
  };
  const egg = (b, mat, x, y, z, r, sx, sy, sz) => { const m = ball(b, mat, x, y, z, r); m.scale.set(sx, sy, sz); return m; };
  // a rounded strip along [x, y, z] points
  const strip = (b, mat, path, r) => put(b, new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path.map((p) => new THREE.Vector3(...p))), 14, r, 7), mat), 0, 0, 0);
  return { ...kit, drum, hoop, egg, strip };
}
// a tube of changing width along [x, y, z, radius] points: hats and curled toes
function sweep(corners, sides = 12) {
  const smooth = (pick) => new THREE.CatmullRomCurve3(corners.map(pick)).getPoints(corners.length * 3);
  const wide = smooth((c) => new THREE.Vector3(c[3], 0, 0)), path = smooth((c) => new THREE.Vector3(c[0], c[1], c[2])).map((p, i) => [p.x, p.y, p.z, wide[i].x]);
  const pos = [], uv = [], idx = [], P = path.map(([x, y, z]) => new THREE.Vector3(x, y, z)), Y = new THREE.Vector3(0, 1, 0);
  P.forEach((p, i) => {
    const along = P[Math.min(i + 1, P.length - 1)].clone().sub(P[Math.max(i - 1, 0)]).normalize();
    const n = Y.clone().cross(along).normalize(), b = along.clone().cross(n), r = path[i][3];
    for (let j = 0; j <= sides; j++) {
      const a = (j / sides) * 2 * Math.PI, v = p.clone().addScaledVector(n, Math.cos(a) * r).addScaledVector(b, Math.sin(a) * r);
      pos.push(v.x, v.y, v.z); uv.push((j / sides) * 2, i / (P.length - 1));
      if (i && j) { const k = i * (sides + 1) + j, d = k - sides - 1; idx.push(d - 1, d, k, d - 1, k, k - 1); }
    }
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}
const ARMS = [[1, 2, 3], [-1, 4, 5]], LEGS = [[1, 6, 7, 0], [-1, 8, 9, 1]];     // side, upper, lower, foot

function face(kit, skin, rosy) {
  const { HEAD, egg, ball } = kit, dark = plain(0x140c0a, 0.25);
  egg(HEAD, skin, 0, 0, 1.68, 0.098, 1, 0.94, 1.1);
  ball(HEAD, rosy, 0.104, 0, 1.678, 0.019);
  for (const s of [1, -1]) {
    ball(HEAD, dark, 0.087, s * 0.036, 1.705, 0.013);
    egg(HEAD, rosy, 0.078, s * 0.052, 1.668, 0.02, 0.5, 1, 0.8);
  }
}

export function santa(base) {
  const kit = tailor(base), { HEAD, put, box, ball, drum, hoop, egg, strip, blade, onFoot } = kit;
  const red = cloth([196, 20, 18]), fur = cloth([226, 222, 214], 0.5), black = plain(0x16130f, 0.45), gold = plain(0xe0a030, 0.28, 0.9);
  const skin = plain(0xd99a78, 0.7), rosy = plain(0xd0584a, 0.6);
  // coat
  drum(0, red, 0, 0, 0.90, 1.08, 0.142, 0.158, 0.86);
  hoop(0, fur, 0, 0, 0.905, 0.15, 0.025, 0.86);
  drum(1, red, 0, 0, 1.06, 1.32, 0.158, 0.152, 0.95);
  drum(1, red, 0, 0, 1.32, 1.50, 0.095, 0.158, 0.95);
  egg(1, red, 0.03, 0, 1.19, 0.158, 0.96, 1, 0.9);
  drum(1, black, 0.008, 0, 1.075, 1.13, 0.166, 0.163, 1);
  box(1, gold, 0.17, 0, 1.103, 0.02, 0.085, 0.07);
  box(1, black, 0.178, 0, 1.103, 0.012, 0.05, 0.036);
  strip(1, fur, [[0.182, 0, 1.13], [0.18, 0, 1.22], [0.15, 0, 1.33], [0.118, 0, 1.42], [0.085, 0, 1.5]], 0.021);
  egg(1, red, -0.004, 0, 1.43, 0.12, 0.8, 1.62, 0.6);
  drum(1, skin, 0, 0, 1.48, 1.62, 0.055, 0.06);
  hoop(1, fur, 0, 0, 1.505, 0.085, 0.034);
  // head: a big beard, and a cap that flops back
  face(kit, skin, rosy);
  egg(HEAD, fur, -0.032, 0, 1.665, 0.093, 0.9, 1.02, 1);
  egg(HEAD, fur, 0.052, 0, 1.605, 0.082, 0.8, 1.05, 0.72);
  egg(HEAD, fur, 0.066, 0, 1.555, 0.062, 0.8, 1, 1);
  egg(HEAD, fur, 0.076, 0, 1.505, 0.036, 0.8, 0.9, 1.3);
  for (const s of [1, -1]) {
    egg(HEAD, fur, 0.022, s * 0.078, 1.655, 0.034, 1.1, 0.7, 1.5);
    egg(HEAD, fur, 0.103, s * 0.031, 1.648, 0.027, 0.7, 1.45, 0.62).rotation.x = -s * 0.35;
    egg(HEAD, fur, 0.093, s * 0.036, 1.731, 0.017, 0.6, 1.4, 0.6).rotation.x = -s * 0.2;
  }
  hoop(HEAD, fur, 0, 0, 1.76, 0.086, 0.028);
  put(HEAD, new THREE.Mesh(sweep([[0, 0, 0, 0.1], [-0.005, 0, 0.05, 0.094], [-0.028, 0.004, 0.1, 0.076], [-0.075, 0.012, 0.135, 0.056], [-0.13, 0.024, 0.125, 0.04], [-0.165, 0.034, 0.08, 0.026], [-0.175, 0.038, 0.04, 0.016]]), red), 0, 0, 1.76);
  ball(HEAD, fur, -0.176, 0.039, 1.785, 0.036);
  const stripes = candy([255, 30, 22], [214, 200, 192]);
  for (const [s, up, low] of ARMS) {
    const y = s * 0.24;
    ball(up, red, 0, y, 1.43, 0.066);
    drum(up, red, 0, y, 1.17, 1.43, 0.064, 0.055);
    ball(low, red, 0, y, 1.16, 0.057);
    drum(low, red, 0, y, 0.95, 1.16, 0.054, 0.056);
    hoop(low, fur, 0, y, 0.945, 0.044, 0.022);
    egg(low, black, 0, y, 0.89, 0.046, 1, 0.9, 1.05);
    blade(low, y, gold, black, stripes);
  }
  for (const [s, up, low, k] of LEGS) {
    const y = s * 0.11;
    ball(up, red, 0, y, 0.92, 0.082);
    drum(up, red, 0, y, 0.52, 0.92, 0.079, 0.068);
    ball(low, red, 0, y, 0.50, 0.069);
    drum(low, red, 0, y, 0.30, 0.50, 0.066, 0.058);
    hoop(low, fur, 0, y, 0.315, 0.054, 0.022);
    drum(low, black, 0, y, 0.07, 0.31, 0.062, 0.05);
    onFoot(k, new THREE.Mesh(new THREE.BoxGeometry(0.29, 0.115, 0.024), black), 0.05, 0, -0.068);
    const toe = new THREE.Mesh(new THREE.IcosahedronGeometry(0.06, 2), black); toe.scale.set(1.45, 0.95, 0.8);
    const heel = new THREE.Mesh(new THREE.IcosahedronGeometry(0.058, 2), black); heel.scale.set(1.15, 0.95, 1.1);
    onFoot(k, toe, 0.105, 0, -0.035); onFoot(k, heel, -0.012, 0, -0.02);
  }
}

// a sour green fellow who has helped himself to a festive outfit, in blue
export function grump(base) {
  const kit = tailor(base), { HEAD, put, box, ball, drum, hoop, egg, strip, blade, onFoot } = kit;
  const green = cloth([98, 156, 42], 0.36), pale = cloth([146, 190, 74], 0.3), blue = cloth([28, 78, 220]), navy = cloth([18, 32, 104]);
  const fur = cloth([216, 224, 236], 0.5), gold = plain(0xe8b040, 0.25, 0.9), dark = plain(0x10180a, 0.4);
  // furry hips and a pot belly showing through an open coat
  drum(0, green, 0, 0, 0.88, 1.08, 0.13, 0.115, 0.86);
  drum(0, blue, -0.012, 0, 0.91, 1.08, 0.142, 0.156, 0.84);
  hoop(0, fur, -0.012, 0, 0.912, 0.148, 0.023, 0.84);
  drum(1, blue, -0.012, 0, 1.06, 1.34, 0.15, 0.148, 0.9);
  drum(1, blue, 0, 0, 1.34, 1.50, 0.085, 0.15, 0.9);
  egg(1, pale, 0.045, 0, 1.20, 0.13, 0.98, 0.9, 1.15);
  for (const s of [1, -1]) strip(1, fur, [[0.108, s * 0.086, 1.08], [0.107, s * 0.088, 1.2], [0.1, s * 0.078, 1.34], [0.086, s * 0.055, 1.43], [0.07, s * 0.036, 1.5]], 0.021);
  egg(1, blue, -0.012, 0, 1.43, 0.12, 0.74, 1.62, 0.6);
  drum(1, green, 0, 0, 1.48, 1.64, 0.056, 0.062);
  drum(1, navy, 0.004, 0, 1.07, 1.115, 0.158, 0.156, 1.02);
  box(1, gold, 0.166, 0, 1.092, 0.02, 0.075, 0.062);
  box(1, navy, 0.174, 0, 1.092, 0.012, 0.044, 0.03);
  hoop(1, fur, 0, 0, 1.505, 0.084, 0.032);
  // head: pear shaped, with a wide smirk, yellow eyes and a heavy frown
  egg(HEAD, green, -0.006, 0, 1.70, 0.09, 1, 0.92, 1.15);
  egg(HEAD, green, 0.018, 0, 1.635, 0.094, 0.92, 1.1, 0.72);
  egg(HEAD, pale, 0.066, 0, 1.64, 0.06, 0.85, 1.25, 0.72);
  egg(HEAD, dark, 0.118, 0, 1.668, 0.014, 0.7, 1.2, 0.8);
  const lip = (y, z) => [0.068 + 0.051 * Math.sqrt(Math.max(0, 1 - (y / 0.075) ** 2 - ((z - 1.64) / 0.043) ** 2)), y, z];
  strip(HEAD, dark, [lip(-0.064, 1.647), lip(-0.045, 1.63), lip(-0.01, 1.62), lip(0.03, 1.628), lip(0.05, 1.643), lip(0.058, 1.66)], 0.0042);
  const eye = plain(0xf4dc3c, 0.3), pupil = plain(0xa01810, 0.3);
  eye.emissive.set(0x6a5a08);
  for (const s of [1, -1]) {
    egg(HEAD, eye, 0.076, s * 0.036, 1.714, 0.025, 0.6, 1, 0.95);
    ball(HEAD, pupil, 0.091, s * 0.031, 1.711, 0.0085);
    egg(HEAD, green, 0.086, s * 0.037, 1.738, 0.024, 0.6, 1.5, 0.42).rotation.x = s * 0.45;      // brows, low in the middle
    egg(HEAD, green, 0.004, s * 0.094, 1.64, 0.034, 0.9, 0.8, 1.35);
    const ear = put(HEAD, new THREE.Mesh(new THREE.ConeGeometry(0.022, 0.07, 6), green), -0.015, s * 0.108, 1.71);
    ear.rotation.x = s > 0 ? 0.7 : Math.PI - 0.7;
  }
  hoop(HEAD, fur, 0, 0, 1.775, 0.083, 0.027);
  put(HEAD, new THREE.Mesh(sweep([[0, 0, 0, 0.097], [-0.005, 0, 0.055, 0.09], [-0.026, -0.004, 0.115, 0.072], [-0.07, -0.012, 0.16, 0.053], [-0.128, -0.024, 0.162, 0.037], [-0.172, -0.034, 0.122, 0.025], [-0.188, -0.038, 0.075, 0.015]]), blue), 0, 0, 1.775);
  ball(HEAD, fur, -0.19, -0.039, 1.835, 0.034);
  const stripes = candy([36, 110, 255], [184, 200, 220]);
  for (const [s, up, low] of ARMS) {
    const y = s * 0.24;
    ball(up, blue, 0, y, 1.43, 0.065);
    drum(up, blue, 0, y, 1.17, 1.43, 0.063, 0.053);
    ball(low, blue, 0, y, 1.16, 0.055);
    drum(low, blue, 0, y, 1.0, 1.16, 0.052, 0.056);
    hoop(low, fur, 0, y, 0.995, 0.044, 0.021);
    drum(low, green, 0, y, 0.90, 1.0, 0.043, 0.04);
    egg(low, green, 0, y, 0.89, 0.046, 1, 0.9, 1.05);
    blade(low, y, gold, navy, stripes);
  }
  for (const [s, up, low, k] of LEGS) {
    const y = s * 0.11;
    ball(up, green, 0, y, 0.92, 0.08);
    drum(up, green, 0, y, 0.52, 0.92, 0.076, 0.062);
    ball(low, green, 0, y, 0.50, 0.066);
    drum(low, green, 0, y, 0.20, 0.50, 0.061, 0.052);
    hoop(low, fur, 0, y, 0.2, 0.049, 0.02);
    drum(low, blue, 0, y, 0.07, 0.2, 0.055, 0.047);
    onFoot(k, new THREE.Mesh(new THREE.BoxGeometry(0.27, 0.11, 0.024), navy), 0.04, 0, -0.068);
    const shoe = new THREE.Mesh(new THREE.IcosahedronGeometry(0.056, 2), blue); shoe.scale.set(1.9, 0.95, 0.85);
    onFoot(k, shoe, 0.04, 0, -0.035);
    onFoot(k, new THREE.Mesh(sweep([[0.1, 0, -0.045, 0.045], [0.16, 0, -0.05, 0.032], [0.205, 0, -0.035, 0.024], [0.226, 0, -0.002, 0.018], [0.212, 0, 0.03, 0.012], [0.19, 0, 0.034, 0.007]], 8), blue), 0, 0, 0);
    onFoot(k, new THREE.Mesh(new THREE.IcosahedronGeometry(0.017, 1), fur), 0.186, 0, 0.03);
  }
}

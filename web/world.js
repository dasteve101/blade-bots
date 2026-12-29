// Scene: arena, void, robots, blade trails, sparks, and the post pass (glow, grading, dither).
import * as THREE from "three";

// ---- pixel textures -------------------------------------------------------
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

export function pixels(w, h, fn, color = true) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d"), im = g.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = fn(x, y);
    im.data.set([p[0], p[1], p[2], 255], (y * w + x) * 4);
  }
  g.putImageData(im, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.magFilter = THREE.NearestFilter;                       // chunky up close, calm in the distance
  t.minFilter = THREE.LinearMipmapLinearFilter;
  t.anisotropy = 4;
  if (color) t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
export const shade = (c, k) => c.map((v) => Math.max(0, Math.min(255, v * k)));
const grey = (v) => { const g = Math.max(0, Math.min(255, v * 255)); return [g, g, g]; };
// smooth noise that tiles every n cells
export function tiling(n) {
  const v = Array.from({ length: n * n }, rnd), at = (i, j) => v[(((j % n) + n) % n) * n + (((i % n) + n) % n)], f = (t) => t * t * (3 - 2 * t);
  return (x, y) => {
    const i = Math.floor(x), j = Math.floor(y), a = f(x - i), b = f(y - j);
    return (at(i, j) * (1 - a) + at(i + 1, j) * a) * (1 - b) + (at(i, j + 1) * (1 - a) + at(i + 1, j + 1) * a) * b;
  };
}
// one height drawing gives a surface its colour, its bumps and its shine
export function surface(w, h, fn) {
  const px = Array.from({ length: w * h }, (_, i) => fn(i % w, Math.floor(i / w)));
  const get = (k) => (x, y) => px[y * w + x][k];
  const [c, b, r] = [get(0), get(1), get(2)];
  return { map: pixels(w, h, c), bumpMap: pixels(w, h, (x, y) => grey(b(x, y)), false), roughnessMap: pixels(w, h, (x, y) => grey(r(x, y)), false) };
}

// armour plate: bevelled edge, rivets, a panel seam, scratches to bare metal, grime toward the bottom
function plate(base) {
  const n = tiling(8), fine = tiling(16);
  return surface(64, 64, (x, y) => {
    const e = Math.min(x, y, 63 - x, 63 - y), rivet = Math.hypot(Math.min(x, 63 - x) - 9, Math.min(y, 63 - y) - 9);
    let h = e < 3 ? 0.35 + e * 0.15 : 0.8, k = 0.9 + n(x / 8, y / 8) * 0.22 - y * 0.0035 + (rnd() - 0.5) * 0.06, r = 0.5 + fine(x / 4, y / 4) * 0.25;
    if (e < 2) k *= 1.2;
    if (rivet < 3) { h = 1; k *= 1.18; } else if (rivet < 4.2) { h = 0.55; k *= 0.6; }
    if (Math.abs(y - 34) < 1.5 && e > 6) { h = 0.4; k *= 0.5; }
    let c = shade(base, k);
    if (fine(x / 2.2, y / 9) > 0.86 || (e < 2 && fine(x / 3, y / 3) > 0.55)) { c = shade([176, 168, 158], 0.8 + rnd() * 0.3); r = 0.3; h -= 0.12; }
    return [c, h, r];
  });
}
const steel = () => { const n = tiling(16); return surface(64, 64, (x, y) => { const g = y % 16 < 2 ? 0.55 : 1; return [shade([150, 146, 142], (0.72 + n(x / 4, y / 1.5) * 0.35) * g), g * 0.8, 0.3 + n(x / 4, y / 4) * 0.3]; }); };

function floorTexture() {
  const big = tiling(4), mid = tiling(16), fine = tiling(64), tone = [1, 0.86, 0.9, 1.05];
  return surface(256, 256, (x, y) => {
    const tx = x % 128, ty = y % 128, id = (x >> 7) + (y >> 7) * 2, e = Math.min(tx, ty, 127 - tx, 127 - ty);
    const bolt = Math.hypot(Math.min(tx, 127 - tx) - 14, Math.min(ty, 127 - ty) - 14);
    let k = tone[id] * (0.62 + big(x / 64, y / 64) * 0.3 + mid(x / 16, y / 16) * 0.22 + fine(x / 4, y / 4) * 0.16), h = 0.7 + mid(x / 16, y / 16) * 0.12 + fine(x / 4, y / 4) * 0.08;
    let r = 0.5 + big(x / 64 + 7, y / 64) * 0.4;
    if (e < 2) { k *= 0.22; h = 0; r = 1; } else if (e < 5) { k *= 1.18; h = 0.35 + e * 0.07; }
    if (bolt < 4) { k *= 0.75; h = 0.95; r = 0.35; } else if (bolt < 5.5) { k *= 0.35; h = 0.3; }
    const crack = Math.abs(mid(x / 16 + 3, y / 16 + 9) - 0.5);
    const split = Math.max(0, 1 - crack / 0.045) * Math.min(1, Math.max(0, (big(x / 64, y / 64 + 5) - 0.5) * 8));   // soft sided, so it stays one line
    k *= 1 - 0.6 * split; h -= 0.3 * split;
    return [shade([98, 90, 86], k), h, r];
  });
}
const hazard = () => surface(64, 32, (x, y) => { const on = ((x + y) >> 4) % 2, k = 0.75 + rnd() * 0.25, worn = rnd() < 0.06; return [worn ? [70, 62, 56] : shade(on ? [214, 150, 26] : [30, 26, 24], k), 0.6, on ? 0.5 : 0.8]; });
// the rock under the disc, with fire showing through its cracks
function rock() {
  const a = tiling(8), b = tiling(16), t = (x, y) => a(x / 16, y / 16) * 0.6 + b(x / 8, y / 8) * 0.4;
  const s = surface(128, 128, (x, y) => [shade([86, 66, 56], 0.35 + t(x, y) * 0.8), t(x, y), 0.95]);
  s.emissiveMap = pixels(128, 128, (x, y) => { const c = Math.max(0, 1 - Math.abs(t(x, y) - 0.5) * 26); return [255 * c, 84 * c * c, 12 * c * c * c]; });
  return s;
}

// ---- scene ------------------------------------------------------------------
// Something for metal to reflect: a dark room with a few bright panels.
function reflections(renderer) {
  const room = new THREE.Scene(), panel = (c, k, x, y, z, w, h) => {
    const m = new THREE.Mesh(new THREE.PlaneGeometry(w, h), new THREE.MeshBasicMaterial({ color: new THREE.Color(c).multiplyScalar(k), side: THREE.DoubleSide }));
    m.position.set(x, y, z); m.lookAt(0, 0, 0); room.add(m);
  };
  room.background = new THREE.Color(0x0b0a10);
  panel(0xffe8c8, 9, 4, 8, 3, 5, 3); panel(0x90a8ff, 4, -8, 3, -4, 3, 6); panel(0xff5a28, 3, 0, -8, 0, 9, 9); panel(0xffc890, 3, 6, 1, -7, 2, 7);
  const gen = new THREE.PMREMGenerator(renderer), map = gen.fromScene(room, 0.03).texture;
  gen.dispose();
  return map;
}

export function buildWorld(R, renderer) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  scene.environment = reflections(renderer);
  scene.environmentRotation.set(Math.PI / 2, 0, 0);        // the world is z-up
  scene.environmentIntensity = 0.55;
  scene.add(new THREE.HemisphereLight(0xa8a0b8, 0x4a2010, 0.55));
  const key = new THREE.DirectionalLight(0xffe6c4, 3.4);
  key.position.set(5, -7, 13);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  Object.assign(key.shadow.camera, { left: -R - 1, right: R + 1, top: R + 1, bottom: -R - 1, near: 1, far: 32 });
  key.shadow.bias = -0.0006; key.shadow.normalBias = 0.02; key.shadow.radius = 3;
  scene.add(key);
  const back = new THREE.DirectionalLight(0x6c86ff, 1.5);  // cool light from behind picks out the outlines
  back.position.set(-6, 8, 5);
  scene.add(back);
  const flash = new THREE.PointLight(0xffb050, 0, 9, 1.4);
  scene.add(flash);

  const steel = new THREE.MeshStandardMaterial({ ...floorTexture(), bumpScale: 2.2, metalness: 0.25 });
  const hz = hazard(), stripes = new THREE.MeshStandardMaterial({ ...hz, bumpScale: 1, metalness: 0.2 });
  const glow = new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 0.36, 0.06).multiplyScalar(2.6) });
  const rk = rock(), stone = new THREE.MeshStandardMaterial({ ...rk, bumpScale: 5, emissive: 0xffffff, emissiveIntensity: 1.6, side: THREE.DoubleSide });
  let built = null;
  // The disc, r metres in radius. Everything on it keeps its size, there is just less of it.
  const setDisc = (r) => {
    if (built?.r === r) return;
    if (built) { scene.remove(built.group); built.group.traverse((m) => m.geometry?.dispose()); }
    const group = new THREE.Group(), share = r / R;
    built = { r, group };
    scene.add(group);

    const disc = new THREE.CircleGeometry(r, 96);
    const p = disc.attributes.position, uv = disc.attributes.uv;
    for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 3, p.getY(i) / 3);
    const floor = new THREE.Mesh(disc, steel);
    floor.receiveShadow = true;
    group.add(floor);

    for (const t of Object.values(hz)) t.repeat.set(Math.round(40 * share), 1);
    const ring = new THREE.RingGeometry(r - 0.32, r, 96, 1);
    const rp = ring.attributes.position, ruv = ring.attributes.uv;
    for (let i = 0; i < rp.count; i++) ruv.setXY(i, (i % 97) / 96, i >= rp.count / 2 ? 1 : 0);
    const rim = new THREE.Mesh(ring, stripes);
    rim.position.z = 0.004;
    rim.receiveShadow = true;
    group.add(rim);
    // warning lamps around the edge
    const n = Math.round(32 * share), lamps = new THREE.InstancedMesh(new THREE.BoxGeometry(0.07, 0.2, 0.05), glow, n), put = new THREE.Object3D();
    for (let i = 0; i < n; i++) {
      const a = ((i + 0.5) / n) * 2 * Math.PI;
      put.position.set(Math.cos(a) * (r - 0.02), Math.sin(a) * (r - 0.02), 0.0); put.rotation.z = a; put.updateMatrix();
      lamps.setMatrixAt(i, put.matrix);
    }
    group.add(lamps);

    const around = Math.max(2, Math.round(9 * share));
    for (const t of Object.values(rk)) t.repeat.set(around, 1);
    const under = new THREE.Mesh(new THREE.CylinderGeometry(r, r * 0.4, 4, 64, 6, true), stone);
    const up = under.geometry.attributes.position;
    for (let i = 0; i < up.count; i++) if (Math.abs(up.getY(i)) < 1.9) {   // rough, but the seam must still meet
      const a = Math.atan2(up.getZ(i), up.getX(i)), k = 1 + 0.07 * Math.sin(a * 7 + up.getY(i) * 3) + 0.05 * Math.sin(a * 13 - up.getY(i) * 5);
      up.setX(i, up.getX(i) * k); up.setZ(i, up.getZ(i) * k);
    }
    under.geometry.computeVertexNormals();
    under.rotation.x = Math.PI / 2;
    under.position.z = -2;
    group.add(under);
    const base = new THREE.Mesh(new THREE.CircleGeometry(r * 0.4, 64), stone);
    const bp = base.geometry.attributes.position, buv = base.geometry.attributes.uv;
    for (let i = 0; i < bp.count; i++) buv.setXY(i, bp.getX(i) / 5 / around, bp.getY(i) / 5);   // undo the repeats around the side
    base.position.z = -4;
    group.add(base);
  };
  setDisc(R);

  // the void: slow red and violet clouds, a fire far below, and stars
  const sky = new THREE.Group();
  const dome = new THREE.Mesh(new THREE.SphereGeometry(95, 32, 24), new THREE.ShaderMaterial({
    side: THREE.BackSide, depthWrite: false,
    vertexShader: "varying vec3 d; void main(){ d = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: `
      varying vec3 d;
      float h(vec3 p){ p = fract(p * .3183099 + .1); p *= 17.; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
      float n(vec3 x){ vec3 i = floor(x), f = fract(x); f = f * f * (3. - 2. * f);
        return mix(mix(mix(h(i), h(i + vec3(1,0,0)), f.x), mix(h(i + vec3(0,1,0)), h(i + vec3(1,1,0)), f.x), f.y),
                   mix(mix(h(i + vec3(0,0,1)), h(i + vec3(1,0,1)), f.x), mix(h(i + vec3(0,1,1)), h(i + vec3(1,1,1)), f.x), f.y), f.z); }
      void main(){
        vec3 v = normalize(d), q = v * 2.6 + 4.;
        float a = n(q) * .5 + n(q * 2.1) * .28 + n(q * 4.3) * .15 + n(q * 8.7) * .07, b = n(q * 1.3 + 9.);
        float cloud = smoothstep(.36, .74, a);
        vec3 c = mix(vec3(.15, .016, .014), vec3(.045, .02, .13), smoothstep(.3, .7, b)) * cloud * 1.1;
        c += vec3(.5, .09, .015) * pow(max(0., -v.z), 3.) * (.35 + .65 * a);
        gl_FragColor = vec4(c + vec3(.002, .002, .004), 1.);
      }`,
  }));
  dome.renderOrder = -2;
  sky.add(dome);
  const N = 1400, stars = new Float32Array(N * 3), col = new Float32Array(N * 3);
  for (let i = 0; i < N; i++) {
    const u = rnd() * 2 - 1, a = rnd() * 6.283, s = Math.sqrt(1 - u * u), k = 0.1 + rnd() ** 5 * 1.6;
    stars.set([s * Math.cos(a) * 90, s * Math.sin(a) * 90, u * 90], i * 3);
    col.set(rnd() < 0.3 ? [k, k * 0.5, k * 0.35] : [k * 0.8, k * 0.85, k], i * 3);
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute("position", new THREE.BufferAttribute(stars, 3));
  sg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  sky.add(new THREE.Points(sg, new THREE.PointsMaterial({ size: 1.5, sizeAttenuation: false, vertexColors: true, depthWrite: false })));
  scene.add(sky);
  return { scene, flash, sky, setDisc };
}

// ---- robots -------------------------------------------------------------------
// Every part is placed in rest-pose coordinates, then attached to its body.
// It can change its look at any time: each is built when first worn, and only one shows.
export function buildRobot(scene, M, color) {
  const red = color === "red";
  const main = new THREE.MeshStandardMaterial({ ...plate(red ? [206, 34, 22] : [36, 78, 214]), bumpScale: 1.4, metalness: 0.45 });
  const dark = new THREE.MeshStandardMaterial({ ...plate(red ? [104, 22, 18] : [24, 40, 118]), bumpScale: 1.4, metalness: 0.55 });
  const metal = new THREE.MeshStandardMaterial({ ...steel(), bumpScale: 1, metalness: 0.9 });
  const glow = new THREE.MeshBasicMaterial({ color: new THREE.Color(red ? 0xffa020 : 0x40d0ff).multiplyScalar(3.2) });
  const edge = new THREE.MeshStandardMaterial({ color: 0xe4e8f0, metalness: 1, roughness: 0.18, emissive: red ? 0x601408 : 0x0a2868, emissiveIntensity: 0.5 });
  const hotEdge = new THREE.MeshBasicMaterial({ color: new THREE.Color(red ? 0xff3a18 : 0x2a78ff).multiplyScalar(2.4) });
  const com = [...M.com, M.head], HEAD = 10;             // the head is its own piece so it can come off
  const bodies = com.map(() => { const g = new THREE.Group(); scene.add(g); return g; });
  const feet = [[7, 1], [9, -1]].map(([b, s]) => {          // each foot turns on its ankle
    const ankle = new THREE.Group();
    ankle.position.set(-com[b][0], s * 0.11 - com[b][1], 0.08 - com[b][2]);
    bodies[b].add(ankle);
    return ankle;
  });
  let on = [...bodies, ...feet];                             // what new pieces are fixed to: the parts themselves, or the layer of a look

  const put = (b, mesh, x, y, z) => {
    mesh.position.set(x - com[b][0], y - com[b][1], z - com[b][2]);
    mesh.castShadow = mesh.receiveShadow = true;
    on[b].add(mesh);
    return mesh;
  };
  const box = (b, mat, x, y, z, sx, sy, sz) => put(b, new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat), x, y, z);
  const ball = (b, mat, x, y, z, r) => put(b, new THREE.Mesh(new THREE.IcosahedronGeometry(r, 2), mat), x, y, z);
  // tapered limb with chamfered corners: top and bottom (x, y) half-widths
  const limb = (b, mat, x, y, z0, z1, top, bot) => {
    const corner = [[1, 0.62], [0.62, 1], [-0.62, 1], [-1, 0.62], [-1, -0.62], [-0.62, -1], [0.62, -1], [1, -0.62]], h = (z1 - z0) / 2, pos = [], uv = [];
    const at = (i, up) => { const w = up ? top : bot, c = corner[i % 8]; return [c[0] * w[0], c[1] * w[1], up ? h : -h]; };
    const tri = (...v) => v.forEach(([q, u, t]) => { pos.push(...q); uv.push(u, t); });
    for (let i = 0; i < 8; i++) {
      // broad faces show most of a plate, the narrow chamfers just its edge
      const [u0, u1] = i % 2 ? [0, 1] : [0.02, 0.06], a0 = at(i, 0), b0 = at(i + 1, 0), a1 = at(i, 1), b1 = at(i + 1, 1);
      tri([a0, u0, 0], [b0, u1, 0], [b1, u1, 1]); tri([a0, u0, 0], [b1, u1, 1], [a1, u0, 1]);
      tri([[0, 0, h], 0.5, 0.5], [a1, 0.3, 0.3], [b1, 0.7, 0.3]); tri([[0, 0, -h], 0.5, 0.5], [b0, 0.7, 0.3], [a0, 0.3, 0.3]);
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
    g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
    g.computeVertexNormals();
    return put(b, new THREE.Mesh(g, mat), x, y, (z0 + z1) / 2);
  };

  // a round plate with the two small holes of a tsuba, and a raised rim
  const round = new THREE.Shape().absarc(0, 0, M.guard[1] - 0.004, 0, 2 * Math.PI);
  for (const s of [1, -1]) round.holes.push(new THREE.Path().absellipse(0, s * 0.027, 0.014, 0.007, 0, 2 * Math.PI));
  const tsuba = new THREE.ExtrudeGeometry(round, { depth: 0.007, bevelEnabled: false, curveSegments: 20 }).translate(0, 0, -0.0035);
  const rim = new THREE.TorusGeometry(M.guard[1] - 0.005, 0.0055, 8, 32), brass = new THREE.MeshStandardMaterial({ color: 0xc8963c, metalness: 1, roughness: 0.35 });
  // blade: a flattened spike fixed to the fist
  const dir = new THREE.Vector3(M.tip[0] - M.hand[0], 0, M.tip[2] - M.hand[2]), len = dir.length();
  dir.normalize();
  const blade = (b, y, guard, grip, groove) => {
    const bl = new THREE.Group();
    bl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir);
    put(b, bl, M.hand[0], y, M.hand[2]);
    const part = (g, mat, z) => { const m = new THREE.Mesh(g, mat); m.position.z = z; m.castShadow = true; bl.add(m); };
    part(tsuba, guard, M.guard[0]);
    part(rim, brass, M.guard[0]);
    part(new THREE.BoxGeometry(0.056, 0.027, 0.02), brass, M.guard[0] + 0.014);       // the collar that holds the blade
    part(new THREE.BoxGeometry(0.035, 0.035, 0.2), grip, -0.02);
    const g = new THREE.BoxGeometry(0.052, 0.022, len - 0.08, 1, 1, 2), a = g.attributes.position;
    for (let i = 0; i < a.count; i++) if (a.getZ(i) > 0.1) { a.setX(i, 0.012); a.setY(i, 0); }
    g.computeVertexNormals();
    part(g, edge, 0.08 + (len - 0.08) / 2);
    const core = new THREE.BoxGeometry(0.014, 0.026, len - 0.2), p = core.attributes.position, uv = core.attributes.uv;     // a glowing groove down the middle
    for (let i = 0; i < p.count; i++) uv.setXY(i, p.getZ(i) * 5, (p.getX(i) + p.getY(i)) * 5);
    part(core, groove, 0.08 + (len - 0.2) / 2);
  };
  const onFoot = (k, mesh, x, y, z) => {                     // from the ankle, along the sole
    const at = new THREE.Vector3(x, y, z).applyAxisAngle(new THREE.Vector3(0, 1, 0), -M.foot_pitch);
    mesh.position.copy(at); mesh.rotation.y = -M.foot_pitch; mesh.castShadow = true;
    on[bodies.length + k].add(mesh);
  };

  const plain = () => {
    // Every shape stays close to the one the physics uses (_CAPS in sim.py), so that what looks like a hit is one.
    // pelvis, chest, head
    limb(0, dark, 0, 0, 0.87, 1.05, [0.10, 0.15], [0.08, 0.10]);
    box(0, metal, 0.09, 0, 0.95, 0.05, 0.10, 0.12);
    ball(1, metal, 0, 0, 1.10, 0.09);
    limb(1, metal, 0, 0, 1.10, 1.24, [0.09, 0.11], [0.08, 0.10]);
    limb(1, main, 0, 0, 1.20, 1.40, [0.15, 0.152], [0.118, 0.125]);
    limb(1, main, 0, 0, 1.40, 1.53, [0.085, 0.10], [0.15, 0.152]);
    for (const s of [1, -1]) box(1, metal, 0, s * 0.165, 1.435, 0.07, 0.09, 0.05);      // collar bones
    box(1, dark, -0.13, 0, 1.33, 0.06, 0.15, 0.18);
    box(1, glow, 0.147, 0, 1.36, 0.02, 0.07, 0.07);
    box(1, metal, 0, 0, 1.54, 0.09, 0.09, 0.08);
    limb(HEAD, main, 0, 0, 1.57, 1.66, [0.102, 0.098], [0.075, 0.07]);
    limb(HEAD, main, 0, 0, 1.66, 1.79, [0.08, 0.072], [0.102, 0.098]);
    box(HEAD, glow, 0.093, 0, 1.70, 0.025, 0.12, 0.035);
    box(HEAD, metal, 0.08, 0, 1.615, 0.045, 0.08, 0.045);
    if (red) for (const s of [1, -1]) {            // horns
      const h = put(HEAD, new THREE.Mesh(new THREE.ConeGeometry(0.022, 0.09, 4), metal), 0.01, s * 0.062, 1.80);
      h.rotation.set(Math.PI / 2 - s * 0.45, 0, 0);
    } else {                                       // crest
      box(HEAD, metal, -0.01, 0, 1.805, 0.13, 0.026, 0.05);
    }

    for (const [s, bu, bf, bt, bs] of [[1, 2, 3, 6, 7], [-1, 4, 5, 8, 9]]) {
      const ya = s * 0.24, yl = s * 0.11;
      // arm
      ball(bu, dark, 0, ya, 1.43, 0.063);
      limb(bu, main, 0, ya, 1.35, 1.475, [0.036, 0.036], [0.06, 0.058]);
      limb(bu, metal, 0, ya, 1.18, 1.42, [0.05, 0.05], [0.04, 0.04]);
      ball(bf, dark, 0, ya, 1.16, 0.054);
      limb(bf, main, 0, ya, 0.92, 1.13, [0.042, 0.042], [0.048, 0.046]);
      box(bf, metal, 0, ya, 0.885, 0.075, 0.07, 0.065);
      blade(bf, ya, dark, metal, hotEdge);
      // leg
      ball(bt, metal, 0, yl, 0.92, 0.08);
      limb(bt, main, 0, yl, 0.54, 0.89, [0.071, 0.069], [0.06, 0.056]);
      ball(bs, dark, 0.004, yl, 0.50, 0.067);
      limb(bs, metal, 0, yl, 0.10, 0.48, [0.05, 0.05], [0.04, 0.04]);
      limb(bs, main, 0.012, yl, 0.16, 0.44, [0.047, 0.053], [0.042, 0.046]);
      ball(bs, dark, 0, yl, 0.08, 0.043);                      // the ankle, and the foot that turns on it
      onFoot(s < 0 ? 1 : 0, new THREE.Mesh(new THREE.BoxGeometry(0.29, 0.12, 0.05), dark), 0.05, 0, -0.055);
      onFoot(s < 0 ? 1 : 0, new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.11, 0.06), main), 0.02, 0, -0.005);
    }
  };
  // hot metal where a part is being cut through; both halves show it once severed
  const hot = new THREE.MeshBasicMaterial({ color: new THREE.Color(1, 0.17, 0.02).multiplyScalar(1.7) }), wounds = [];
  const wound = (part, parent, child, at, size) => {
    const pair = [parent, child].map((b) => put(b, new THREE.Mesh(new THREE.IcosahedronGeometry(size, 1), hot), ...at));
    pair.forEach((m) => { m.castShadow = false; m.visible = false; });
    wounds.push({ part, pair });
  };
  wound(0, 1, HEAD, [0, 0, 1.56], 0.06);
  M.joints.forEach((J, j) => wound(j + 1, J.parent, J.child, J.anchor, [0.14, 0.085, 0.065, 0.085, 0.065, 0.09, 0.075, 0.09, 0.075][j]));
  const looks = new Map();
  const wear = (look = plain) => {
    if (!looks.has(look)) {
      const parts = on;
      on = parts.map((g) => { const layer = new THREE.Group(); g.add(layer); return layer; });
      looks.set(look, on);
      look({ HEAD, put, box, ball, limb, blade, onFoot });
      on = parts;
    }
    for (const [l, layers] of looks) for (const g of layers) g.visible = l === look;
  };
  wear();
  return { bodies, wounds, feet, wear };
}

// ---- blade trails -----------------------------------------------------------------
// Ribbons swept by the four blades over the last few ticks, brighter the faster they move.
export class Trails {
  constructor(scene, M) {
    this.n = 12; this.M = M; this.pos = []; this.col = [];
    this.mesh = [0, 1, 2, 3].map((k) => {
      const g = new THREE.BufferGeometry(), idx = [];
      for (let i = 0; i + 1 < this.n; i++) idx.push(i * 2, i * 2 + 1, i * 2 + 2, i * 2 + 1, i * 2 + 3, i * 2 + 2);
      g.setIndex(idx);
      g.setAttribute("position", new THREE.BufferAttribute((this.pos[k] = new Float32Array(this.n * 6)), 3));
      g.setAttribute("color", new THREE.BufferAttribute((this.col[k] = new Float32Array(this.n * 6)), 3));
      const m = new THREE.Mesh(g, new THREE.MeshBasicMaterial({ vertexColors: true, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false, side: THREE.DoubleSide }));
      m.frustumCulled = false;
      scene.add(m);
      return m;
    });
    const off = (p, b, y) => new THREE.Vector3(p[0] - M.com[b][0], y - M.com[b][1], p[2] - M.com[b][2]);
    this.ends = [[3, 1], [5, -1]].map(([b, s]) => { const h = off(M.hand, b, s * 0.24), t = off(M.tip, b, s * 0.24); return { b, base: h.clone().lerp(t, 0.62), tip: t }; });
    this.a = new THREE.Vector3(); this.b = new THREE.Vector3(); this.q = new THREE.Quaternion(); this.last = new THREE.Vector3();
  }
  update(frames, head) {
    for (let k = 0; k < 4; k++) {
      const e = this.ends[k & 1], o = ((k >> 1) * 10 + e.b) * 7, P = this.pos[k], C = this.col[k], rgb = k < 2 ? [1, 0.2, 0.06] : [0.12, 0.38, 1];
      for (let i = 0; i < this.n; i++) {
        const t = Math.max(0, head - i * 0.6), j = Math.floor(t), u = t - j, A = frames[j], B = frames[Math.min(j + 1, frames.length - 1)];
        const l = (c) => A[o + c] + (B[o + c] - A[o + c]) * u;
        this.q.set(l(4), l(5), l(6), l(3)).normalize();
        this.a.copy(e.base).applyQuaternion(this.q); this.b.copy(e.tip).applyQuaternion(this.q);
        for (const [v, s] of [[this.a, 0], [this.b, 3]]) { P[i * 6 + s] = v.x += l(0); P[i * 6 + s + 1] = v.y += l(1); P[i * 6 + s + 2] = v.z += l(2); }
        const speed = i ? this.last.distanceTo(this.b) * 100 : 0, glow = Math.min(0.55, Math.max(0, speed - 5) * 0.045) * (1 - i / (this.n - 1)) ** 1.6;
        this.last.copy(this.b);
        for (let c = 0; c < 3; c++) { C[i * 6 + c] = 0; C[i * 6 + 3 + c] = rgb[c] * glow; }
      }
      for (let c = 0; c < 6; c++) C[c] = C[6 + c];
      this.mesh[k].geometry.attributes.position.needsUpdate = this.mesh[k].geometry.attributes.color.needsUpdate = true;
    }
  }
}

// ---- sparks and floor scorches ------------------------------------------------
export class Sparks {
  constructor(scene, R) {
    this.n = 900; this.i = 0; this.R = R;
    this.p = new Float32Array(this.n * 3).fill(-999);
    this.v = new Float32Array(this.n * 3);
    this.life = new Float32Array(this.n);
    this.c = new Float32Array(this.n * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(this.p, 3));
    g.setAttribute("color", new THREE.BufferAttribute(this.c, 3));
    this.pts = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.04, vertexColors: true, blending: THREE.AdditiveBlending, transparent: true, depthWrite: false }));
    this.pts.frustumCulled = false;
    scene.add(this.pts);
    this.stains = []; this.now = 0;                          // now: the frame being shown
    this.scene = scene;
    this.sg = new THREE.CircleGeometry(0.6, 9);
    this.sm = new THREE.MeshBasicMaterial({ color: 0x080504, transparent: true, opacity: 0.6, depthWrite: false });
  }
  burst(x, y, z, count, rgb, speed) {
    for (let k = 0; k < count; k++) {
      const i = this.i = (this.i + 1) % this.n, a = Math.random() * 6.283, u = Math.random() * 1.6 - 0.6;
      const s = speed * (0.3 + Math.random());
      this.p.set([x, y, z], i * 3);
      this.v.set([Math.cos(a) * s, Math.sin(a) * s, u * s + 1], i * 3);
      this.c.set(rgb.map((q, c) => q * (c ? 0.75 : 1.2) * (1 + Math.random() * 2)), i * 3);
      this.life[i] = 0.35 + Math.random() * 0.6;
    }
  }
  stain(x, y) {
    if (Math.hypot(x, y) > this.R - 0.2) return;
    const s = 0.04 + Math.random() * 0.1;
    const m = this.stains.length < 160 ? new THREE.Mesh(this.sg, this.sm) : this.stains.shift();
    m.position.set(x, y, 0.006); m.scale.set(s, s, 1); m.at = this.now;
    this.scene.add(m); this.stains.push(m);
  }
  // after a jump to another part of the fight: no sparks in the air, and no marks from later on
  jump(t) {
    this.life.fill(0); this.p.fill(-999);
    this.stains = this.stains.filter((m) => m.at <= t || void this.scene.remove(m));
  }
  clear() { for (const m of this.stains) this.scene.remove(m); this.stains.length = 0; }
  step(dt) {
    for (let i = 0; i < this.n; i++) {
      if (this.life[i] <= 0) continue;
      const o = i * 3;
      this.life[i] -= dt;
      this.v[o + 2] -= 9.8 * dt;
      for (let k = 0; k < 3; k++) this.p[o + k] += this.v[o + k] * dt;
      if (this.p[o + 2] < 0.02 && Math.hypot(this.p[o], this.p[o + 1]) < this.R && this.p[o + 2] > -0.3) {
        this.p[o + 2] = 0.02; this.v[o + 2] *= -0.4; this.v[o] *= 0.6; this.v[o + 1] *= 0.6;
      }
      if (this.life[i] <= 0) this.p[o + 2] = -999;
    }
    this.pts.geometry.attributes.position.needsUpdate = true;
    this.pts.geometry.attributes.color.needsUpdate = true;
  }
}

// ---- post pass: glow, filmic grading, a hint of dither ---------------
export function buildPost() {
  const target = (o) => new THREE.WebGLRenderTarget(8, 8, { type: THREE.HalfFloatType, depthBuffer: false, ...o });
  const rt = target({ depthBuffer: true, samples: 4, minFilter: THREE.LinearFilter, magFilter: THREE.NearestFilter });
  rt.depthTexture = new THREE.DepthTexture(8, 8);
  const near = [target(), target()], wide = [target(), target()];
  const cam = new THREE.Camera(), scene = new THREE.Scene(), quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2));
  quad.frustumCulled = false;
  scene.add(quad);
  const pass = (uniforms, body) => new THREE.ShaderMaterial({
    uniforms: Object.fromEntries(Object.entries(uniforms).map(([k, value]) => [k, { value }])), depthTest: false, depthWrite: false,
    vertexShader: "varying vec2 u; void main(){ u = uv; gl_Position = vec4(position.xy, 0., 1.); }", fragmentShader: "varying vec2 u;" + body,
  });
  const v2 = () => new THREE.Vector2();
  // keep only what is brighter than white, averaged over a 4x4 block
  const bright = pass({ t: null, px: v2() }, `uniform sampler2D t; uniform vec2 px;
    vec3 g(vec2 o){ vec3 c = min(texture2D(t, u + o * px).rgb, vec3(8.)); float l = max(c.r, max(c.g, c.b)); return c * smoothstep(.8, 1.7, l); }
    void main(){ gl_FragColor = vec4((g(vec2(-1.,-1.)) + g(vec2(1.,-1.)) + g(vec2(-1.,1.)) + g(vec2(1.,1.))) * .25, 1.); }`);
  const blur = pass({ t: null, px: v2() }, `uniform sampler2D t; uniform vec2 px;
    void main(){ vec3 c = texture2D(t, u).rgb * .227; float w[4] = float[4](.194, .121, .054, .016);
      for (int i = 0; i < 4; i++) { vec2 o = px * float(i + 1); c += (texture2D(t, u + o).rgb + texture2D(t, u - o).rgb) * w[i]; } gl_FragColor = vec4(c, 1.); }`);
  const final = pass({ t: rt.texture, d: rt.depthTexture, a: near[0].texture, b: wide[0].texture, near: 0.05, far: 200 }, `
      uniform sampler2D t, d, a, b; uniform float near, far;
      float bayer(ivec2 p){ int x = p.x & 3, y = p.y & 3; int m[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5); return (float(m[y*4+x]) + .5) / 16. - .5; }
      vec3 srgb(vec3 c){ return pow(clamp(c, 0., 1.), vec3(1. / 2.2)); }
      vec3 film(vec3 x){ return clamp((x * (2.51 * x + .03)) / (x * (2.43 * x + .59) + .14), 0., 1.); }
      void main(){
        vec3 c = texture2D(t, u).rgb;
        float z = texture2D(d, u).r, e = near * far / (far - z * (far - near)), dither = bayer(ivec2(gl_FragCoord.xy));
        if (e < 60.) c = mix(c, vec3(.03, .012, .014), clamp((e - 6.) * .028, 0., .55));     // the far side sinks into haze
        c += texture2D(a, u).rgb * .55 + texture2D(b, u).rgb * .5;
        c = srgb(film(c * .92));
        c = mix(vec3(dot(c, vec3(.3, .59, .11))), c, 1.12);
        vec2 v = u - .5; c *= 1. - dot(v, v) * .75;
        gl_FragColor = vec4(floor(c * 40. + .5 + dither * .9) / 40., 1.);                       // just enough banding to stay gritty
      }`);
  const draw = (r, mat, to) => { quad.material = mat; r.setRenderTarget(to); r.render(scene, cam); };
  const soften = (r, from, [x, y]) => {
    for (const [src, dst, dx, dy] of [[from, y, 1, 0], [y, x, 0, 1]]) {
      blur.uniforms.t.value = src.texture; blur.uniforms.px.value.set(dx / dst.width, dy / dst.height); draw(r, blur, dst);
    }
  };
  return {
    rt,
    setSize(w, h) {
      rt.setSize(w, h);
      for (const x of near) x.setSize(Math.ceil(w / 4), Math.ceil(h / 4));
      for (const x of wide) x.setSize(Math.ceil(w / 12), Math.ceil(h / 12));
      bright.uniforms.px.value.set(1 / w, 1 / h);
    },
    render(r) {
      bright.uniforms.t.value = rt.texture;
      draw(r, bright, near[0]);
      soften(r, near[0], near);
      soften(r, near[0], wide);
      draw(r, final, null);
    },
  };
}

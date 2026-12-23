// Scene: arena, void, robots, sparks, and the 256-colour style post pass.
import * as THREE from "three";

// ---- pixel textures -------------------------------------------------------
let seed = 7;
const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);

function pixels(w, h, fn) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const g = c.getContext("2d"), im = g.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = fn(x, y);
    im.data.set([p[0], p[1], p[2], 255], (y * w + x) * 4);
  }
  g.putImageData(im, 0, 0);
  const t = new THREE.CanvasTexture(c);
  t.magFilter = t.minFilter = THREE.NearestFilter;
  t.generateMipmaps = false;
  t.colorSpace = THREE.SRGBColorSpace;
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  return t;
}
const shade = (c, k) => c.map((v) => Math.max(0, Math.min(255, v * k)));

// armour plate: bevelled edge, rivets, scratches and grime toward the bottom
function plate(base) {
  return pixels(16, 16, (x, y) => {
    let k = 0.86 + rnd() * 0.22 - y * 0.012;
    if (x === 0 || y === 0) k *= 1.35;
    if (x === 15 || y === 15) k *= 0.5;
    if ((x === 2 || x === 13) && (y === 2 || y === 13)) k *= 1.6;
    if (y === 8 && x > 1 && x < 14) k *= 0.6;
    if (rnd() < 0.05) k *= 0.55;
    return shade(base, k);
  });
}
const steel = () => pixels(16, 16, (x, y) => shade([112, 108, 104], 0.7 + rnd() * 0.35 + (y % 4 === 0 ? -0.25 : 0)));

function floorTexture() {
  return pixels(64, 64, (x, y) => {
    const tx = x % 32, ty = y % 32, alt = ((x >> 5) + (y >> 5)) % 2;
    let k = (alt ? 0.86 : 1) * (0.78 + rnd() * 0.3);
    if (tx === 0 || ty === 0) k *= 0.35;
    else if (tx === 1 || ty === 1) k *= 1.3;
    if ((tx === 4 || tx === 28) && (ty === 4 || ty === 28)) k *= 0.45;
    return shade([104, 88, 74], k);
  });
}
const hazard = () => pixels(16, 8, (x, y) => shade(((x + y) >> 2) % 2 ? [196, 140, 24] : [34, 28, 24], 0.8 + rnd() * 0.3));
const rock = () => pixels(32, 32, (x, y) => shade([78, 58, 46], 0.45 + rnd() * 0.4 + Math.sin(x * 0.9 + y * 0.35) * 0.18));

// ---- scene ------------------------------------------------------------------
export function buildWorld(R) {
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x000000);
  scene.add(new THREE.HemisphereLight(0xb8a898, 0x40281c, 1.5));
  const key = new THREE.DirectionalLight(0xfff0d8, 2.6);
  key.position.set(5, -7, 13);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  Object.assign(key.shadow.camera, { left: -R - 1, right: R + 1, top: R + 1, bottom: -R - 1, near: 1, far: 32 });
  key.shadow.bias = -0.002;
  scene.add(key);
  const flash = new THREE.PointLight(0xffc060, 0, 7, 1.5);
  scene.add(flash);

  const ft = floorTexture();
  const disc = new THREE.CircleGeometry(R, 48);
  const p = disc.attributes.position, uv = disc.attributes.uv;
  for (let i = 0; i < p.count; i++) uv.setXY(i, p.getX(i) / 3, p.getY(i) / 3);
  const floor = new THREE.Mesh(disc, new THREE.MeshLambertMaterial({ map: ft }));
  floor.receiveShadow = true;
  scene.add(floor);

  const hz = hazard(); hz.repeat.set(64, 1);
  const ring = new THREE.RingGeometry(R - 0.32, R, 48, 1);
  const rp = ring.attributes.position, ruv = ring.attributes.uv;
  for (let i = 0; i < rp.count; i++) {
    const ringRow = i >= rp.count / 2 ? 1 : 0;
    ruv.setXY(i, (i % 49) / 48, ringRow);
  }
  const rim = new THREE.Mesh(ring, new THREE.MeshLambertMaterial({ map: hz }));
  rim.position.z = 0.004;
  rim.receiveShadow = true;
  scene.add(rim);

  const rk = rock(); rk.repeat.set(12, 2);
  const under = new THREE.Mesh(new THREE.CylinderGeometry(R, R * 0.45, 3.2, 48, 3, true),
    new THREE.MeshLambertMaterial({ map: rk, side: THREE.DoubleSide }));
  under.rotation.x = Math.PI / 2;
  under.position.z = -1.6;
  scene.add(under);

  // the void: sparse dim points, nothing else
  const stars = new Float32Array(900 * 3), col = new Float32Array(900 * 3);
  for (let i = 0; i < 900; i++) {
    const u = rnd() * 2 - 1, a = rnd() * 6.283, s = Math.sqrt(1 - u * u), k = 0.15 + rnd() ** 3 * 0.85;
    stars.set([s * Math.cos(a) * 90, s * Math.sin(a) * 90, u * 90], i * 3);
    col.set(rnd() < 0.3 ? [k, k * 0.35, k * 0.25] : [k * 0.8, k * 0.75, k * 0.7], i * 3);
  }
  const sg = new THREE.BufferGeometry();
  sg.setAttribute("position", new THREE.BufferAttribute(stars, 3));
  sg.setAttribute("color", new THREE.BufferAttribute(col, 3));
  const sky = new THREE.Points(sg, new THREE.PointsMaterial({ size: 1, sizeAttenuation: false, vertexColors: true }));
  scene.add(sky);
  return { scene, flash, sky };
}

// ---- robots -------------------------------------------------------------------
// Every part is placed in rest-pose coordinates, then attached to its body.
export function buildRobot(scene, M, color) {
  const red = color === "red";
  const main = new THREE.MeshLambertMaterial({ map: plate(red ? [196, 38, 26] : [44, 80, 204]) });
  const dark = new THREE.MeshLambertMaterial({ map: plate(red ? [110, 24, 20] : [26, 42, 116]) });
  const metal = new THREE.MeshLambertMaterial({ map: steel() });
  const glow = new THREE.MeshBasicMaterial({ color: red ? 0xffc040 : 0x80f0ff });
  const edge = new THREE.MeshLambertMaterial({ color: 0xd8dce4, emissive: red ? 0x702010 : 0x103070 });
  const com = [...M.com, M.head], HEAD = 10;             // the head is its own piece so it can come off
  const bodies = com.map(() => { const g = new THREE.Group(); scene.add(g); return g; });

  const put = (b, mesh, x, y, z) => {
    mesh.position.set(x - com[b][0], y - com[b][1], z - com[b][2]);
    mesh.castShadow = mesh.receiveShadow = true;
    bodies[b].add(mesh);
    return mesh;
  };
  const box = (b, mat, x, y, z, sx, sy, sz) => put(b, new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), mat), x, y, z);
  const ball = (b, mat, x, y, z, r) => put(b, new THREE.Mesh(new THREE.IcosahedronGeometry(r, 0), mat), x, y, z);
  // tapered limb: top and bottom (x, y) half-widths
  const limb = (b, mat, x, y, z0, z1, top, bot) => {
    const g = new THREE.BoxGeometry(1, 1, z1 - z0), a = g.attributes.position;
    for (let i = 0; i < a.count; i++) {
      const w = a.getZ(i) > 0 ? top : bot;
      a.setX(i, Math.sign(a.getX(i)) * w[0]);
      a.setY(i, Math.sign(a.getY(i)) * w[1]);
    }
    g.computeVertexNormals();
    return put(b, new THREE.Mesh(g, mat), x, y, (z0 + z1) / 2);
  };

  // pelvis, chest, head
  limb(0, dark, 0, 0, 0.87, 1.05, [0.10, 0.15], [0.08, 0.10]);
  box(0, metal, 0.09, 0, 0.95, 0.05, 0.10, 0.12);
  ball(1, metal, 0, 0, 1.10, 0.09);
  limb(1, metal, 0, 0, 1.10, 1.24, [0.09, 0.11], [0.08, 0.10]);
  limb(1, main, 0, 0, 1.22, 1.50, [0.13, 0.20], [0.10, 0.13]);
  box(1, dark, -0.15, 0, 1.38, 0.09, 0.22, 0.20);
  box(1, glow, 0.128, 0, 1.38, 0.02, 0.07, 0.07);
  box(1, metal, 0, 0, 1.54, 0.09, 0.09, 0.08);
  limb(HEAD, main, 0.01, 0, 1.57, 1.79, [0.09, 0.075], [0.10, 0.09]);
  box(HEAD, glow, 0.103, 0, 1.70, 0.02, 0.13, 0.035);
  box(HEAD, metal, 0.09, 0, 1.61, 0.05, 0.09, 0.05);
  if (red) for (const s of [1, -1]) {            // horns
    const h = put(HEAD, new THREE.Mesh(new THREE.ConeGeometry(0.03, 0.17, 4), metal), 0.02, s * 0.11, 1.83);
    h.rotation.set(Math.PI / 2 - s * 0.45, 0, 0);
  } else {                                       // crest
    box(HEAD, metal, -0.02, 0, 1.84, 0.20, 0.03, 0.10);
  }

  const dir = new THREE.Vector3(M.tip[0] - M.hand[0], 0, M.tip[2] - M.hand[2]);
  const len = dir.length();
  dir.normalize();
  for (const [s, bu, bf, bt, bs] of [[1, 2, 3, 6, 7], [-1, 4, 5, 8, 9]]) {
    const ya = s * 0.24, yl = s * 0.11;
    // arm
    ball(bu, dark, 0, ya, 1.45, 0.10);
    box(bu, main, 0, ya + s * 0.03, 1.50, 0.18, 0.13, 0.07);
    limb(bu, metal, 0, ya, 1.18, 1.42, [0.05, 0.05], [0.04, 0.04]);
    ball(bf, dark, 0, ya, 1.16, 0.06);
    limb(bf, main, 0, ya, 0.93, 1.13, [0.045, 0.045], [0.06, 0.055]);
    box(bf, metal, 0.01, ya, 0.88, 0.09, 0.08, 0.08);
    // blade: a flattened spike fixed to the fist
    const bl = new THREE.Group();
    bl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), dir);
    put(bf, bl, M.hand[0], ya, M.hand[2]);
    const part = (g, mat, z) => { const m = new THREE.Mesh(g, mat); m.position.z = z; m.castShadow = true; bl.add(m); };
    part(new THREE.BoxGeometry(0.15, 0.05, 0.035), dark, 0.07);
    part(new THREE.BoxGeometry(0.035, 0.035, 0.2), metal, -0.02);
    const g = new THREE.BoxGeometry(0.075, 0.022, len - 0.08, 1, 1, 2), a = g.attributes.position;
    for (let i = 0; i < a.count; i++) if (a.getZ(i) > 0.1) { a.setX(i, 0.012); a.setY(i, 0); }
    g.computeVertexNormals();
    part(g, edge, 0.08 + (len - 0.08) / 2);
    // leg
    ball(bt, metal, 0, yl, 0.92, 0.08);
    limb(bt, main, 0, yl, 0.54, 0.89, [0.08, 0.075], [0.06, 0.055]);
    ball(bs, dark, 0.01, yl, 0.50, 0.075);
    limb(bs, metal, 0, yl, 0.10, 0.48, [0.05, 0.05], [0.04, 0.04]);
    limb(bs, main, 0.025, yl, 0.16, 0.44, [0.05, 0.06], [0.045, 0.05]);
    const foot = new THREE.Group();
    foot.rotation.y = -M.foot_pitch;
    put(bs, foot, 0, yl, 0.08);
    const f1 = new THREE.Mesh(new THREE.BoxGeometry(0.30, 0.13, 0.05), dark);
    f1.position.set(0.05, 0, -0.055);
    const f2 = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.11, 0.06), main);
    f2.position.set(0.02, 0, -0.005);
    f1.castShadow = f2.castShadow = true;
    foot.add(f1, f2);
  }
  // hot metal where a part is being cut through; both halves show it once severed
  const hot = new THREE.MeshBasicMaterial({ color: 0xff9020 }), wounds = [];
  const wound = (part, parent, child, at, size) => {
    const pair = [parent, child].map((b) => put(b, new THREE.Mesh(new THREE.IcosahedronGeometry(size, 0), hot), ...at));
    pair.forEach((m) => { m.castShadow = false; m.visible = false; });
    wounds.push({ part, pair });
  };
  wound(0, 1, HEAD, [0, 0, 1.56], 0.085);
  M.joints.forEach((J, j) => wound(j + 1, J.parent, J.child, J.anchor, [0.17, 0.12, 0.085, 0.12, 0.085, 0.12, 0.1, 0.12, 0.1][j]));
  return { bodies, wounds };
}

// ---- sparks and floor scorches ------------------------------------------------
export class Sparks {
  constructor(scene, R) {
    this.n = 500; this.i = 0; this.R = R;
    this.p = new Float32Array(this.n * 3).fill(-999);
    this.v = new Float32Array(this.n * 3);
    this.life = new Float32Array(this.n);
    this.c = new Float32Array(this.n * 3);
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(this.p, 3));
    g.setAttribute("color", new THREE.BufferAttribute(this.c, 3));
    this.pts = new THREE.Points(g, new THREE.PointsMaterial({ size: 0.045, vertexColors: true }));
    this.pts.frustumCulled = false;
    scene.add(this.pts);
    this.stains = [];
    this.scene = scene;
    this.sg = new THREE.PlaneGeometry(1, 1);
    this.sm = new THREE.MeshBasicMaterial({ color: 0x0c0806 });
  }
  burst(x, y, z, count, rgb, speed) {
    for (let k = 0; k < count; k++) {
      const i = this.i = (this.i + 1) % this.n, a = Math.random() * 6.283, u = Math.random() * 1.6 - 0.6;
      const s = speed * (0.3 + Math.random());
      this.p.set([x, y, z], i * 3);
      this.v.set([Math.cos(a) * s, Math.sin(a) * s, u * s + 1], i * 3);
      this.c.set(rgb.map((q) => q * (0.6 + Math.random() * 0.4)), i * 3);
      this.life[i] = 0.35 + Math.random() * 0.6;
    }
  }
  stain(x, y) {
    if (Math.hypot(x, y) > this.R - 0.2) return;
    const s = 0.04 + Math.random() * 0.1;
    const m = this.stains.length < 160 ? new THREE.Mesh(this.sg, this.sm) : this.stains.shift();
    m.position.set(x, y, 0.006); m.scale.set(s, s, 1);
    this.scene.add(m); this.stains.push(m);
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

// ---- post pass: distance darkening, fixed palette, ordered dither ---------------
export function buildPost() {
  const ramps = [[255, 244, 226], [255, 60, 40], [70, 110, 255], [214, 160, 112], [255, 176, 48], [128, 232, 255], [150, 128, 108]];
  const steps = 12, data = new Uint8Array(ramps.length * steps * 4);
  ramps.forEach((r, i) => {
    for (let s = 0; s < steps; s++) data.set([...r.map((v) => Math.round(v * (s / (steps - 1)) ** 1.25)), 255], (i * steps + s) * 4);
  });
  const pal = new THREE.DataTexture(data, steps, ramps.length);
  pal.needsUpdate = true;
  const rt = new THREE.WebGLRenderTarget(320, 200, { minFilter: THREE.NearestFilter, magFilter: THREE.NearestFilter });
  rt.texture.colorSpace = THREE.SRGBColorSpace;
  rt.depthTexture = new THREE.DepthTexture(320, 200);
  const mat = new THREE.ShaderMaterial({
    uniforms: { t: { value: rt.texture }, d: { value: rt.depthTexture }, pal: { value: pal }, near: { value: 0.05 }, far: { value: 200 } },
    vertexShader: "varying vec2 u; void main(){ u = uv; gl_Position = vec4(position.xy, 0., 1.); }",
    fragmentShader: `
      varying vec2 u; uniform sampler2D t, d, pal; uniform float near, far;
      float bayer(ivec2 p){ int x = p.x & 3, y = p.y & 3; int m[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5); return (float(m[y*4+x]) + .5) / 16. - .5; }
      vec3 srgb(vec3 c){ return pow(clamp(c, 0., 1.), vec3(1. / 2.2)); }
      void main(){
        vec3 c = srgb(texture2D(t, u).rgb);
        float z = texture2D(d, u).r;
        float e = near * far / (far - z * (far - near));
        if (z < 1. && e < 60.) c *= clamp(1.18 - floor(e * 1.2) / 1.2 * .042, .3, 1.1);
        c += bayer(ivec2(gl_FragCoord.xy)) * .055;
        float best = 9.; vec3 o = c;
        for (int j = 0; j < ${ramps.length}; j++) for (int i = 0; i < ${steps}; i++) {
          vec3 q = texelFetch(pal, ivec2(i, j), 0).rgb, k = q - c;
          float l = dot(k * k, vec3(.9, 1.2, .8));
          if (l < best) { best = l; o = q; }
        }
        gl_FragColor = vec4(o, 1.);
      }`,
    depthTest: false, depthWrite: false,
  });
  const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), mat);
  quad.frustumCulled = false;
  const scene = new THREE.Scene();
  scene.add(quad);
  return { rt, scene, cam: new THREE.Camera() };
}

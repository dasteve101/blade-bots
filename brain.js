// Runs both fighters' networks: WebGPU compute if the browser has it, plain JS if not.
// Weight layout comes from combat/export.py: mean, 1/std, then weights[in][out], bias per layer.
// A size written "+256" is a layer that adds its result to its input.

export function layout(spec) {
  const sizes = spec.map(Number);
  let o = sizes[0] * 2;
  const layers = [];
  for (let l = 0; l + 1 < sizes.length; l++) {
    const [n, m] = [sizes[l], sizes[l + 1]];
    layers.push({ n, m, w: o, b: o + n * m, skip: typeof spec[l + 1] === "string" });
    o += n * m + m;
  }
  return { sizes, layers, total: o };
}

const normalize = (W, obs, n) => Float32Array.from({ length: n }, (_, i) => Math.max(-6, Math.min(6, (obs[i] - W[i]) * W[n + i])));

export class CpuBrains {
  name = "CPU";
  constructor(spec, weights) { const { sizes, layers } = layout(spec); this.sizes = sizes; this.W = weights; this.L = layers; }
  async act(obs) {
    return obs.map((o, r) => {
      const W = this.W[r];
      let x = normalize(W, o, this.sizes[0]);
      this.L.forEach(({ n, m, w, b, skip }, l) => {
        const y = new Float32Array(m);
        for (let j = 0; j < m; j++) {
          let s = W[b + j];
          for (let i = 0; i < n; i++) s += x[i] * W[w + i * m + j];
          y[j] = l < this.L.length - 1 && s < 0 ? Math.exp(s) - 1 : s;
          if (skip) y[j] += x[j];
        }
        x = y;
      });
      return x;
    });
  }
  destroy() {}
}

const WGSL = `
struct Layer { n: u32, m: u32, w: u32, b: u32, src: u32, dst: u32, elu: u32, skip: u32 }
@group(0) @binding(0) var<storage, read> W: array<f32>;
@group(0) @binding(1) var<storage, read_write> A: array<f32>;
@group(0) @binding(2) var<uniform> L: Layer;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let j = id.x;
  if (j >= L.m) { return; }
  var s = W[L.b + j];
  for (var i = 0u; i < L.n; i++) { s += A[L.src + i] * W[L.w + i * L.m + j]; }
  s = select(s, exp(s) - 1., L.elu == 1u && s < 0.);
  if (L.skip == 1u) { s += A[L.src + j]; }
  A[L.dst + j] = s;
}`;

let gpu = null;
async function getDevice() {
  if (!globalThis.navigator?.gpu) throw new Error("this browser has no WebGPU");
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error("no WebGPU adapter");
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: WGSL });
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
  device.lost.then(() => (gpu = null));
  return { device, pipeline };
}

export class GpuBrains {
  name = "WEBGPU";
  static async create(sizes, weights) {
    gpu ??= await getDevice();
    return new GpuBrains(sizes, weights, gpu);
  }
  constructor(spec, weights, { device, pipeline }) {
    const { sizes, layers, total } = layout(spec);
    Object.assign(this, { sizes, W: weights, device, pipeline });
    const U = GPUBufferUsage, act = sizes.reduce((a, b) => a + b);
    const buf = (size, usage) => device.createBuffer({ size, usage });
    this.out = sizes.at(-1);
    this.act_ = act;
    this.weights = buf(total * 8, U.STORAGE | U.COPY_DST);
    this.acts = buf(act * 8, U.STORAGE | U.COPY_DST | U.COPY_SRC);
    this.read = buf(this.out * 8, U.MAP_READ | U.COPY_DST);
    this.uniforms = [];
    // one bind group per (layer, robot); both robots share a layer's slot in the pass
    this.steps = layers.flatMap(({ n, m, w, b, skip }, l) => [0, 1].map((r) => {
      const src = r * act + sizes.slice(0, l).reduce((p, q) => p + q, 0);
      const u = buf(32, U.UNIFORM | U.COPY_DST);
      device.queue.writeBuffer(u, 0, new Uint32Array([n, m, w + r * total, b + r * total, src, src + n, l < layers.length - 1 ? 1 : 0, skip ? 1 : 0]));
      this.uniforms.push(u);
      const entries = [this.weights, this.acts, u].map((buffer, binding) => ({ binding, resource: { buffer } }));
      return { groups: Math.ceil(m / 64), bind: device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries }) };
    }));
    weights.forEach((wt, r) => device.queue.writeBuffer(this.weights, r * total * 4, wt));
  }
  async act(obs) {
    const { device, act_: act, out } = this;
    obs.forEach((o, r) => device.queue.writeBuffer(this.acts, r * act * 4, normalize(this.W[r], o, this.sizes[0])));
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(this.pipeline);
    for (const s of this.steps) { pass.setBindGroup(0, s.bind); pass.dispatchWorkgroups(s.groups); }
    pass.end();
    for (const r of [0, 1]) enc.copyBufferToBuffer(this.acts, ((r + 1) * act - out) * 4, this.read, r * out * 4, out * 4);
    device.queue.submit([enc.finish()]);
    await this.read.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(this.read.getMappedRange().slice(0));
    this.read.unmap();
    return [a.subarray(0, out), a.subarray(out)];
  }
  destroy() { for (const b of [this.weights, this.acts, this.read, ...this.uniforms]) b.destroy(); }
}

// Prefer WebGPU, but only trust it after it agrees with the CPU on a real observation.
export async function makeBrains(sizes, weights, obs, wantGpu = true) {
  const cpu = new CpuBrains(sizes, weights);
  if (!wantGpu) return { brains: cpu, why: "chosen" };
  try {
    const g = await GpuBrains.create(sizes, weights), [a, b] = [await g.act(obs), await cpu.act(obs)];
    let worst = 0;
    a.forEach((x, r) => x.forEach((v, i) => (worst = Math.max(worst, Math.abs(v - b[r][i])))));
    if (!(worst < 1e-2)) { g.destroy(); throw new Error(`WebGPU result is off by ${worst}`); }
    return { brains: g, why: "", worst };
  } catch (e) {
    return { brains: cpu, why: e.message };
  }
}

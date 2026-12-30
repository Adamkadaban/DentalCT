// Runs the two bundled 3D U-Nets directly in WebGPU compute shaders.
// ONNX Runtime's WebGPU backend has no fast path for 3D convolutions; this engine reads the same
// .onnx files and is far quicker. Work is submitted in short bursts, so a slow or display-driving
// GPU keeps responding while it runs.
// Feature maps are channels-last, 4 channels per vec4: index = ((z*H + y)*W + x)*G + g.

// ---------- minimal ONNX reader (graph nodes and initializers only) ----------
const utf8 = new TextDecoder();
function* fields(bytes, start = 0, end = bytes.length) {
  let at = start;
  const varint = () => { let value = 0, scale = 1; for (;;) { const b = bytes[at++]; value += (b & 127) * scale; if (b < 128) return value; scale *= 128; } };
  while (at < end) {
    const key = varint(), id = Math.floor(key / 8), wire = key & 7;
    if (wire === 0) yield { id, value: varint() };
    else if (wire === 2) { const length = varint(); yield { id, from: at, to: at + length }; at += length; }
    else if (wire === 5) { yield { id, float: new DataView(bytes.buffer, bytes.byteOffset + at, 4).getFloat32(0, true) }; at += 4; }
    else if (wire === 1) at += 8;
    else throw new Error("unsupported model file");
  }
}
const packed = (bytes, f) => {
  if (f.value !== undefined) return [f.value];
  const out = []; let at = f.from;
  while (at < f.to) { let value = 0, scale = 1; for (;;) { const b = bytes[at++]; value += (b & 127) * scale; if (b < 128) break; scale *= 128; } out.push(value); }
  return out;
};
export function readOnnx(bytes) {
  const nodes = [], tensors = new Map();
  const text = (f) => utf8.decode(bytes.subarray(f.from, f.to));
  for (const top of fields(bytes)) if (top.id === 7) for (const f of fields(bytes, top.from, top.to)) {
    if (f.id === 1) {
      const node = { inputs: [], outputs: [], op: "", attributes: {} };
      for (const n of fields(bytes, f.from, f.to)) {
        if (n.id === 1) node.inputs.push(text(n)); else if (n.id === 2) node.outputs.push(text(n)); else if (n.id === 4) node.op = text(n);
        else if (n.id === 5) {
          let name = "", value;
          for (const a of fields(bytes, n.from, n.to)) {
            if (a.id === 1) name = text(a); else if (a.id === 2) value = a.float; else if (a.id === 3) value = a.value;
            else if (a.id === 8) value = (value || []).concat(packed(bytes, a));
          }
          node.attributes[name] = value;
        }
      }
      nodes.push(node);
    } else if (f.id === 5) {
      const tensor = { dims: [], type: 0, raw: null }; let name = "";
      for (const t of fields(bytes, f.from, f.to)) {
        if (t.id === 1) tensor.dims.push(...packed(bytes, t)); else if (t.id === 2) tensor.type = t.value;
        else if (t.id === 8) name = text(t); else if (t.id === 9) tensor.raw = bytes.slice(t.from, t.to);
      }
      tensors.set(name, tensor);
    }
  }
  return { nodes, tensors };
}

let halfTable = null;
function halfToFloat(half) {
  if (!halfTable) {
    halfTable = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) {
      const sign = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, m = h & 1023;
      halfTable[h] = sign * (e === 0 ? m * 2 ** -24 : e === 31 ? (m ? NaN : Infinity) : (1 + m / 1024) * 2 ** (e - 15));
    }
  }
  const out = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) out[i] = halfTable[half[i]];
  return out;
}
const floats = (tensor) => {
  if (tensor.type === 1) return new Float32Array(tensor.raw.buffer);
  if (tensor.type === 10) return halfToFloat(new Uint16Array(tensor.raw.buffer));
  throw new Error("unsupported weight type");
};
const scratchF = new Float32Array(1), scratchU = new Uint32Array(scratchF.buffer);
function toHalf(v) {
  scratchF[0] = v;
  const x = scratchU[0], sign = (x >>> 16) & 0x8000, e = ((x >>> 23) & 255) - 112, m = x & 0x7fffff;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) return e < -10 ? sign : sign | (((m | 0x800000) >> (1 - e)) + 0x1000) >> 13;
  return sign | (((e << 23) | m) + 0x1000) >> 13;
}

// ---------- graph -> steps ----------
// Steps: conv (inputs: 1 or 2 maps, concatenated), norm (instance norm + leaky ReLU, in place),
// up (transposed conv with kernel == stride) and head (1x1x1 conv, softmax, best two classes).
export function planNetwork({ nodes, tensors }) {
  const alias = new Map(), concat = new Map(), steps = [], head = [];
  const resolve = (name) => { while (alias.has(name)) name = alias.get(name); return name; };
  const weight = (name) => tensors.get(resolve(name));
  for (const n of nodes) {
    if (n.op === "Cast") { alias.set(n.outputs[0], n.inputs[0]); continue; }
    if (n.op === "Concat") { concat.set(n.outputs[0], n.inputs.map(resolve)); continue; }
    if (n.op === "LeakyRelu") {
      const last = steps[steps.length - 1];
      if (last?.kind !== "norm" || last.output !== resolve(n.inputs[0])) throw new Error("unsupported network layout");
      last.slope = n.attributes.alpha ?? 0.01; alias.set(n.outputs[0], n.inputs[0]); continue;
    }
    if (n.op === "InstanceNormalization") {
      steps.push({ kind: "norm", output: resolve(n.inputs[0]), scale: weight(n.inputs[1]), bias: weight(n.inputs[2]), epsilon: n.attributes.epsilon ?? 1e-5, slope: 1 });
      alias.set(n.outputs[0], n.inputs[0]); continue;
    }
    if (n.op === "Conv" || n.op === "ConvTranspose") {
      const w = weight(n.inputs[1]), bias = n.inputs[2] ? weight(n.inputs[2]) : null, kernel = w.dims.slice(2), source = resolve(n.inputs[0]);
      if (n.op === "Conv" && kernel.every((k) => k === 1)) { head.push({ w, bias, source }); continue; }
      const step = { kind: n.op === "Conv" ? "conv" : "up", inputs: concat.get(source) || [source], output: n.outputs[0], w, bias, stride: n.attributes.strides };
      if (step.kind === "conv" ? kernel.some((k) => k !== 3) || n.attributes.pads.some((p) => p !== 1) : kernel.some((k, a) => k !== step.stride[a])) throw new Error("unsupported convolution");
      steps.push(step);
    }
  }
  if (!head.length || head.some((h) => h.source !== head[0].source)) throw new Error("unsupported network head");
  steps.push({ kind: "head", inputs: [head[0].source], parts: head });
  return steps;
}

// ---------- shaders ----------
const HEADER = (f16) => `${f16 ? "enable f16;\nalias F=f16;alias V=vec4<f16>;alias M=mat4x4<f16>;" : "alias F=f32;alias V=vec4<f32>;alias M=mat4x4<f32>;"}
struct Slab{z0:u32,a:u32,b:u32,c:u32};@group(0) @binding(0) var<uniform> slab:Slab;`;

function convShader(f16, { inDims, outDims, groupsIn, groupsOut, stride, batch }) {
  const two = groupsIn.length === 2, [D, H, W] = inDims, [, h, w] = outDims;
  const sets = Array.from({ length: batch }, (_, o) => o);
  const accumulate = (name, count, base) => `for(var i=0u;i<${count}u;i++){let v=${name}[at*${count}u+i];
      ${sets.map((o) => `a${o}+=weights[((k*${batch}u+${o}u)*${groupsIn.reduce((p, q) => p + q, 0)}u+${base}u+i)+base]*v;`).join("")}}`;
  return `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> A:array<V>;${two ? "@group(0) @binding(2) var<storage,read> B:array<V>;" : ""}
@group(0) @binding(3) var<storage,read> weights:array<M>;@group(0) @binding(4) var<storage,read> bias:array<V>;
@group(0) @binding(5) var<storage,read_write> result:array<V>;
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${w}u||id.y>=${h}u){return;}
  let z=id.z+slab.z0;let first=slab.a;let base=(first/${batch}u)*27u*${batch * groupsIn.reduce((p, q) => p + q, 0)}u;
  ${sets.map((o) => `var a${o}=bias[first+${o}u];`).join("")}
  let c=vec3i(vec3u(id.x*${stride[2]}u,id.y*${stride[1]}u,z*${stride[0]}u));var k=0u;
  for(var dz=-1;dz<=1;dz++){for(var dy=-1;dy<=1;dy++){for(var dx=-1;dx<=1;dx++){
    let p=c+vec3i(dx,dy,dz);
    if(all(p>=vec3i(0))&&p.x<${W}&&p.y<${H}&&p.z<${D}){let at=u32((p.z*${H}+p.y)*${W}+p.x);
      ${accumulate("A", groupsIn[0], 0)}${two ? accumulate("B", groupsIn[1], groupsIn[0]) : ""}}
    k++;}}}
  let o=((z*${h}u+id.y)*${w}u+id.x)*${groupsOut}u+first;${sets.map((s) => `result[o+${s}u]=a${s};`).join("")}
}`;
}
function upShader(f16, { inDims, outDims, groupsIn, groupsOut, stride }) {
  const [, H, W] = inDims, [, h, w] = outDims, [sz, sy, sx] = stride;
  return `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> A:array<V>;@group(0) @binding(3) var<storage,read> weights:array<M>;
@group(0) @binding(4) var<storage,read> bias:array<V>;@group(0) @binding(5) var<storage,read_write> result:array<V>;
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${w}u||id.y>=${h}u){return;}
  let z=id.z+slab.z0;let at=(((z/${sz}u)*${H}u+id.y/${sy}u)*${W}u+id.x/${sx}u)*${groupsIn[0]}u;
  let k=((z%${sz}u)*${sy}u+id.y%${sy}u)*${sx}u+id.x%${sx}u;let o=((z*${h}u+id.y)*${w}u+id.x)*${groupsOut}u;
  for(var g=0u;g<${groupsOut}u;g++){var a=bias[g];for(var i=0u;i<${groupsIn[0]}u;i++){a+=weights[(g*${sz * sy * sx}u+k)*${groupsIn[0]}u+i]*A[at+i];}result[o+g]=a;}
}`;
}
const CHUNK = 4096;
const sumShader = (f16, { voxels, groups, chunks }) => `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> A:array<V>;@group(0) @binding(5) var<storage,read_write> sums:array<vec4f>;
var<workgroup> s:array<vec4f,128>;var<workgroup> q:array<vec4f,128>;
@compute @workgroup_size(128) fn main(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) l:u32){
  var a=vec4f(0);var b=vec4f(0);let begin=w.x*${CHUNK}u+l*${CHUNK / 128}u;
  for(var v=begin;v<min(begin+${CHUNK / 128}u,${voxels}u);v++){let x=vec4f(A[v*${groups}u+w.y]);a+=x;b+=x*x;}
  s[l]=a;q[l]=b;workgroupBarrier();
  if(l==0u){var t=vec4f(0);var u=vec4f(0);for(var i=0u;i<128u;i++){t+=s[i];u+=q[i];}let o=(w.y*${chunks}u+w.x)*2u;sums[o]=t;sums[o+1u]=u;}
}`;
const statsShader = (f16, { voxels, chunks, epsilon }) => `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> sums:array<vec4f>;@group(0) @binding(3) var<storage,read> affine:array<vec4f>;
@group(0) @binding(5) var<storage,read_write> result:array<vec4f>;
@compute @workgroup_size(1) fn main(@builtin(workgroup_id) w:vec3u){
  var t=vec4f(0);var u=vec4f(0);for(var i=0u;i<${chunks}u;i++){let o=(w.x*${chunks}u+i)*2u;t+=sums[o];u+=sums[o+1u];}
  let mean=t/${voxels}.;let gain=affine[w.x*2u]/sqrt(max(u/${voxels}.-mean*mean,vec4f(0))+${epsilon.toExponential()});
  result[w.x*2u]=gain;result[w.x*2u+1u]=affine[w.x*2u+1u]-mean*gain;
}`;
const applyShader = (f16, { outDims: [, h, w], groups, slope }) => `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> stats:array<vec4f>;@group(0) @binding(5) var<storage,read_write> A:array<V>;
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${w}u||id.y>=${h}u){return;}
  let o=(((id.z+slab.z0)*${h}u+id.y)*${w}u+id.x)*${groups}u;
  for(var g=0u;g<${groups}u;g++){let x=vec4f(A[o+g])*stats[g*2u]+stats[g*2u+1u];A[o+g]=V(select(x*${slope.toFixed(6)},x,x>=vec4f(0)));}
}`;
// Output per voxel: best class | second class << 8 | P(best) << 16 | P(second) << 24.
const headShader = (f16, { outDims: [, h, w], groupsIn, classes }) => { const G = Math.ceil(classes / 4); return `${HEADER(f16)}
@group(0) @binding(1) var<storage,read> A:array<V>;@group(0) @binding(3) var<storage,read> weights:array<M>;
@group(0) @binding(4) var<storage,read> bias:array<V>;@group(0) @binding(5) var<storage,read_write> result:array<u32>;
@compute @workgroup_size(8,8,1) fn main(@builtin(global_invocation_id) id:vec3u){
  if(id.x>=${w}u||id.y>=${h}u){return;}
  let v=((id.z+slab.z0)*${h}u+id.y)*${w}u+id.x;var logit:array<vec4f,${G}>;
  var b1=-1e30;var b2=-1e30;var c1=0u;var c2=0u;
  for(var g=0u;g<${G}u;g++){var a=bias[g];for(var i=0u;i<${groupsIn[0]}u;i++){a+=weights[g*${groupsIn[0]}u+i]*A[v*${groupsIn[0]}u+i];}
    let l=vec4f(a);logit[g]=l;
    for(var e=0u;e<4u;e++){let c=g*4u+e;if(c>=${classes}u){break;}let x=l[e];if(x>b1){b2=b1;c2=c1;b1=x;c1=c;}else if(x>b2){b2=x;c2=c;}}}
  var total=0.;for(var c=0u;c<${classes}u;c++){total+=exp(logit[c/4u][c%4u]-b1);}
  result[v]=c1|(c2<<8u)|(u32(round(255./total))<<16u)|(u32(round(255.*exp(b2-b1)/total))<<24u);
}`; };

// ---------- engine ----------
const groupsOf = (channels) => Math.ceil(channels / 4), product = (a) => a.reduce((x, y) => x * y, 1);

export async function requestGpu(powerPreference = "high-performance") {
  let adapter = await navigator.gpu?.requestAdapter({ powerPreference });
  // Right after the browser starts, the first request can come back empty.
  for (let i = 0; navigator.gpu && !adapter && i < 3; i++) { await new Promise((r) => setTimeout(r, 400)); adapter = await navigator.gpu.requestAdapter({ powerPreference }); }
  if (!adapter || adapter.info?.isFallbackAdapter) throw new Error("no WebGPU adapter");
  const f16 = adapter.features.has("shader-f16");
  const device = await adapter.requestDevice({
    requiredFeatures: f16 ? ["shader-f16"] : [],
    requiredLimits: { maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, maxBufferSize: adapter.limits.maxBufferSize },
  });
  return { device, f16 };
}

// patch: [z, y, x], each divisible by the network's total stride (16, 32, 32).
export async function createUNet({ device, f16 }, bytes, patch) {
  let failure = null;
  device.lost.then((info) => { failure = failure || new Error(`GPU device lost: ${info.message || info.reason}`); });
  const steps = planNetwork(readOnnx(bytes)), all = [];
  device.pushErrorScope("out-of-memory"); device.pushErrorScope("validation");
  const buffer = (size, usage) => {
    if (usage & GPUBufferUsage.STORAGE && size > device.limits.maxStorageBufferBindingSize) { for (const b of all) b.destroy(); throw Object.assign(new Error("this GPU's buffers are too small for this tile"), { memory: true }); }
    const b = device.createBuffer({ size: Math.ceil(size / 16) * 16, usage }); all.push(b); return b; };
  const STORAGE = GPUBufferUsage.STORAGE, scalar = f16 ? 2 : 4;
  const upload = (data) => { const b = buffer(data.byteLength, STORAGE | GPUBufferUsage.COPY_DST); device.queue.writeBuffer(b, 0, data); return b; };
  const uploadReal = (values) => {
    if (!f16) return upload(values);
    const half = new Uint16Array(values.length);
    for (let i = 0; i < values.length; i++) half[i] = toHalf(values[i]);
    return upload(half);
  };

  // Buffers are reused as soon as the last layer reading them has run.
  const lastUse = new Map();
  steps.forEach((s, i) => { for (const name of s.inputs || [s.output]) lastUse.set(name, i); });
  const free = [], maps = new Map();
  const acquire = (size) => { const at = free.findIndex((b) => b.size === Math.ceil(size / 16) * 16); return at >= 0 ? free.splice(at, 1)[0] : buffer(size, STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC); };
  const release = (index) => { for (const [name, map] of maps) if (lastUse.get(name) === index) { free.push(map.buffer); maps.delete(name); } };

  const passes = [];
  // One pass = one shader over all z of the output, splittable into z slabs. cost: multiply-adds per z.
  const add = (code, bindings, groups, { depth = 1, cost = 0, first = 0 } = {}) => passes.push({ code, bindings, groups, depth, cost, first });
  const planar = (dims) => [Math.ceil(dims[2] / 8), Math.ceil(dims[1] / 8)];

  const input = buffer(product(patch) * 4 * scalar, STORAGE | GPUBufferUsage.COPY_DST);
  let result = null, peak = 0;
  steps.forEach((s, index) => {
    if (s.kind === "norm") {
      const map = maps.get(s.output), voxels = product(map.dims), groups = groupsOf(map.channels), chunks = Math.ceil(voxels / CHUNK);
      const affine = new Float32Array(groups * 8), scale = floats(s.scale), bias = floats(s.bias);
      for (let c = 0; c < map.channels; c++) { affine[Math.floor(c / 4) * 8 + c % 4] = scale[c]; affine[Math.floor(c / 4) * 8 + 4 + c % 4] = bias[c]; }
      const partial = acquire(groups * chunks * 32), stats = acquire(groups * 32);
      add(sumShader(f16, { voxels, groups, chunks }), { 1: map.buffer, 5: partial }, [chunks, groups]);
      add(statsShader(f16, { voxels, chunks, epsilon: s.epsilon }), { 1: partial, 3: upload(affine), 5: stats }, [groups, 1]);
      add(applyShader(f16, { outDims: map.dims, groups, slope: s.slope }), { 1: stats, 5: map.buffer }, planar(map.dims), { depth: map.dims[0], cost: product(map.dims.slice(1)) * map.channels });
      free.push(partial, stats);
    } else {
      const sources = s.inputs.map((name) => maps.get(name) || { buffer: input, dims: patch, channels: 1 });
      const inDims = sources[0].dims, groupsIn = sources.map((m) => groupsOf(m.channels)), inGroups = groupsIn.reduce((a, b) => a + b, 0);
      if (sources.length === 2 && sources[0].channels % 4) throw new Error("unsupported channel count");
      if (s.kind === "head") {
        const classes = s.parts.reduce((n, p) => n + p.w.dims[0], 0), C = sources[0].channels, matrices = new Float32Array(groupsOf(classes) * inGroups * 16), bias = new Float32Array(groupsOf(classes) * 4);
        let at = 0;
        for (const part of s.parts) {
          const w = floats(part.w), b = part.bias ? floats(part.bias) : null;
          for (let o = 0; o < part.w.dims[0]; o++, at++) { if (b) bias[at] = b[o]; for (let i = 0; i < C; i++) matrices[(Math.floor(at / 4) * inGroups + Math.floor(i / 4)) * 16 + (i % 4) * 4 + at % 4] = w[o * C + i]; }
        }
        result = buffer(product(inDims) * 4, STORAGE | GPUBufferUsage.COPY_SRC);
        add(headShader(f16, { outDims: inDims, groupsIn, classes }), { 1: sources[0].buffer, 3: uploadReal(matrices), 4: uploadReal(bias), 5: result }, planar(inDims), { depth: inDims[0], cost: product(inDims.slice(1)) * C * classes });
      } else {
        const up = s.kind === "up", [O, I] = up ? [s.w.dims[1], s.w.dims[0]] : s.w.dims, kernel = s.w.dims.slice(2), K = product(kernel);
        const outDims = inDims.map((n, a) => up ? n * s.stride[a] : Math.ceil(n / s.stride[a])), groupsOut = groupsOf(O), weights = floats(s.w);
        // Several output groups per invocation reuse each loaded input value.
        const batch = up ? 1 : groupsOut % 4 === 0 ? 4 : 1, matrices = new Float32Array(groupsOut * K * inGroups * 16);
        for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) for (let k = 0; k < K; k++) {
          const og = Math.floor(o / 4), ig = Math.floor(i / 4), source = up ? (i * O + o) * K + k : (o * I + i) * K + k;
          const slot = up ? (og * K + k) * inGroups + ig : (Math.floor(og / batch) * K * batch + k * batch + og % batch) * inGroups + ig;
          matrices[slot * 16 + (i % 4) * 4 + o % 4] = weights[source];
        }
        const bias = new Float32Array(groupsOut * 4); if (s.bias) bias.set(floats(s.bias));
        const map = { buffer: acquire(product(outDims) * groupsOut * 4 * scalar), dims: outDims, channels: O };
        const bindings = { 1: sources[0].buffer, 3: uploadReal(matrices), 4: uploadReal(bias), 5: map.buffer };
        if (sources.length === 2) bindings[2] = sources[1].buffer;
        const cost = product(outDims.slice(1)) * O * I * (up ? 1 : K);
        if (up) add(upShader(f16, { inDims, outDims, groupsIn, groupsOut, stride: s.stride }), bindings, planar(outDims), { depth: outDims[0], cost });
        else {
          const code = convShader(f16, { inDims, outDims, groupsIn, groupsOut, stride: s.stride, batch });
          for (let first = 0; first < groupsOut; first += batch) add(code, bindings, planar(outDims), { depth: outDims[0], cost: cost * batch / groupsOut, first });
        }
        maps.set(s.output, map);
      }
    }
    peak = Math.max(peak, all.reduce((n, b) => n + b.size, 0));
    release(index);
  });

  // Uniform slabs: one 256-byte slot per possible dispatch (z slab x pass).
  const slots = passes.reduce((n, p) => n + p.depth, 0), uniform = buffer(slots * 256, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST), table = new Uint32Array(slots * 64);
  let slot = 0;
  for (const p of passes) { p.slot = slot; for (let z = 0; z < p.depth; z++, slot++) { table[slot * 64] = z; table[slot * 64 + 1] = p.first; } }
  device.queue.writeBuffer(uniform, 0, table);
  // The slab uniform uses a dynamic offset, so pipelines need explicit layouts. Compiled in parallel.
  const compiled = new Map();
  for (const { code } of passes) {
    if (compiled.has(code)) continue;
    const entries = [...code.matchAll(/@binding\((\d)\) var<(uniform|storage,read_write|storage,read)>/g)].map(([, binding, kind]) => ({
      binding: +binding, visibility: GPUShaderStage.COMPUTE,
      buffer: kind === "uniform" ? { type: "uniform", hasDynamicOffset: true } : { type: kind === "storage,read" ? "read-only-storage" : "storage" },
    }));
    const group = device.createBindGroupLayout({ entries });
    compiled.set(code, { group, pipeline: device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [group] }), compute: { module: device.createShaderModule({ code }), entryPoint: "main" } }) });
  }
  for (const p of passes) {
    const { group, pipeline: ready } = compiled.get(p.code);
    p.pipeline = await ready;
    p.bind = device.createBindGroup({ layout: group, entries: [{ binding: 0, resource: { buffer: uniform, size: 16 } }, ...Object.entries(p.bindings).map(([binding, b]) => ({ binding: +binding, resource: { buffer: b } }))] });
  }
  const readback = buffer(product(patch) * 4, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
  const invalid = await device.popErrorScope(), memory = await device.popErrorScope();
  const destroy = () => { for (const b of all) b.destroy(); };
  if (invalid || memory) { destroy(); throw Object.assign(new Error((invalid || memory).message), { memory: !!memory }); }

  const totalCost = passes.reduce((n, p) => n + p.cost * p.depth, 0), voxels = product(patch);
  let rate = 0; // multiply-adds per ms, measured
  return {
    peakBytes: peak, totalCost, get rate() { return rate; }, destroy,
    // burstMs: target length of one GPU submission. restMs: idle time between bursts.
    async run(tile, { burstMs = 12, restMs = 0, cancelled = null } = {}) {
      const packedInput = f16 ? new Uint16Array(voxels * 4) : new Float32Array(voxels * 4);
      for (let i = 0; i < voxels; i++) packedInput[i * 4] = f16 ? toHalf(tile[i]) : tile[i];
      device.queue.writeBuffer(input, 0, packedInput);
      let encoder = null, pass = null, queued = 0;
      const flush = async () => {
        if (!encoder) return;
        pass.end(); device.queue.submit([encoder.finish()]); encoder = null;
        const started = performance.now(); await device.queue.onSubmittedWorkDone();
        if (failure) throw failure;
        const took = Math.max(0.2, performance.now() - started);
        // Only sizeable bursts say anything about throughput.
        if (queued > 2e8) rate = rate ? rate * 0.7 + 0.3 * queued / took : queued / took;
        queued = 0;
        if (restMs) await new Promise((r) => setTimeout(r, restMs));
        if (cancelled?.()) throw Object.assign(new Error("cancelled"), { cancelled: true });
      };
      for (const p of passes) {
        let z = 0;
        while (z < p.depth) {
          const budget = Math.max(3e8, (rate || 1e8) * burstMs);
          const count = p.cost ? Math.max(1, Math.min(p.depth - z, Math.floor((budget - queued) / p.cost))) : p.depth;
          if (!encoder) { encoder = device.createCommandEncoder(); pass = encoder.beginComputePass(); }
          pass.setPipeline(p.pipeline); pass.setBindGroup(0, p.bind, [(p.slot + z) * 256]);
          pass.dispatchWorkgroups(p.groups[0], p.groups[1], p.cost ? count : 1);
          queued += p.cost * count; z += count;
          if (queued >= budget * 0.95) await flush();
        }
      }
      await flush();
      encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(result, 0, readback, 0, voxels * 4); device.queue.submit([encoder.finish()]); encoder = null;
      await readback.mapAsync(GPUMapMode.READ);
      const out = new Uint32Array(readback.getMappedRange().slice(0, voxels * 4)); readback.unmap();
      if (failure) throw failure;
      return out;
    },
  };
}

// Multiply-adds per ms on this GPU, from a synthetic convolution (needs no model file). Runs in
// short bursts and takes a fraction of a second even on small integrated GPUs.
export async function measureGpu({ device, f16 }) {
  const dims = [16, 64, 64], groups = 16, macs = product(dims) * 64 * 64 * 27, made = [];
  const buffer = (size, usage = GPUBufferUsage.STORAGE) => { const b = device.createBuffer({ size, usage }); made.push(b); return b; };
  const scalar = f16 ? 2 : 4, code = convShader(f16, { inDims: dims, outDims: dims, groupsIn: [groups], groupsOut: groups, stride: [1, 1, 1], batch: 4 });
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } });
  const map = product(dims) * groups * 4 * scalar, list = [buffer(16, GPUBufferUsage.UNIFORM), buffer(map), buffer(groups * groups * 27 * 16 * scalar), buffer(groups * 4 * scalar), buffer(map)];
  const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [0, 1, 3, 4, 5].map((binding, i) => ({ binding, resource: { buffer: list[i] } })) });
  // Repeat inside one submission until it takes a few ms, so submission overhead doesn't dominate.
  let best = Infinity, repeat = 1;
  for (let i = 0; i < 8; i++) {
    const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bind); for (let r = 0; r < repeat; r++) pass.dispatchWorkgroups(8, 8, dims[0]); pass.end();
    const started = performance.now(); device.queue.submit([encoder.finish()]); await device.queue.onSubmittedWorkDone();
    const took = performance.now() - started; if (i) best = Math.min(best, took / repeat);
    if (took * 2 < 15) repeat *= 2; else if (i > 2) break;
  }
  for (const b of made) b.destroy();
  return macs / 4 / Math.max(best, 0.05);
}

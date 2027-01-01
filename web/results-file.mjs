// Tooth-finding results as a portable file (.dentalct): raw model outputs plus the scan fingerprint.
// Lets someone compute once (or on a faster computer) and reopen later without re-running the models.
// Layout (gzip-compressed): "DCTR" | u32 header length | JSON header | teeth | pulp?
// Version 2: teeth is four byte planes (best class, second class, their probabilities), pulp is a
// probability per voxel. Version 1 (plain labels) still opens.
import { packLabels } from "./anatomy.mjs?v=20270101a";
const MAGIC = [0x44, 0x43, 0x54, 0x52];
const MAX_HEADER = 1 << 16, MAX_LABELS = 1 << 29;
const product = (shape) => shape.reduce((a, b) => a * b, 1);
const isShape = (s) => Array.isArray(s) && s.length === 3 && s.every((n) => Number.isInteger(n) && n > 0 && n <= 2048);

// Byte planes compress far better than interleaved 32-bit values.
function toPlanes(packed) {
  const n = packed.length, out = new Uint8Array(n * 4);
  for (let i = 0; i < n; i++) { const v = packed[i]; out[i] = v; out[n + i] = v >>> 8; out[2 * n + i] = v >>> 16; out[3 * n + i] = v >>> 24; }
  return out;
}
function fromPlanes(bytes) {
  const n = bytes.length / 4, out = new Uint32Array(n);
  for (let i = 0; i < n; i++) out[i] = (bytes[i] | bytes[n + i] << 8 | bytes[2 * n + i] << 16 | bytes[3 * n + i] << 24) >>> 0;
  return out;
}

// teeth: Uint32Array of packed top-two predictions; pulp: Uint8Array of probabilities.
export async function encodeResults({ fingerprint, shape, spacing, models, teeth, teethShape, pulp = null, pulpShape = null }) {
  if (teeth.length * 4 > MAX_LABELS || (pulp?.length || 0) > MAX_LABELS) throw new Error("this scan is too large to save results for");
  const header = new TextEncoder().encode(JSON.stringify({
    schema: "dentalct-results", version: 2, created: new Date().toISOString(),
    scan: { fingerprint, shape, spacing_mm: spacing },
    models, teeth: { shape: teethShape }, pulp: pulp ? { shape: pulpShape } : null,
    note: "Automatic predictions computed in DentalCT. Not expert-verified; not a diagnosis.",
  }));
  const prefix = new Uint8Array(8);
  prefix.set(MAGIC); new DataView(prefix.buffer).setUint32(4, header.length, true);
  const parts = [prefix, header, toPlanes(teeth), ...(pulp ? [pulp] : [])];
  return new Response(new Blob(parts).stream().pipeThrough(new CompressionStream("gzip"))).blob();
}

export async function looksLikeResults(file) {
  if (/\.dentalct$/i.test(file.name)) return true;
  // Renamed files are recognised by what's inside: compressed scans (.nii.gz) start the same way.
  try { const { value } = await file.slice(0, 65536).stream().pipeThrough(new DecompressionStream("gzip")).getReader().read(); return MAGIC.every((m, i) => value[i] === m); } catch { return false; }
}

export async function decodeResults(file) {
  let bytes;
  try { bytes = new Uint8Array(await new Response(file.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer()); }
  catch { throw new Error("not a DentalCT results file"); }
  if (bytes.length < 8 || MAGIC.some((m, i) => bytes[i] !== m)) throw new Error("not a DentalCT results file");
  const length = new DataView(bytes.buffer).getUint32(4, true);
  if (length > MAX_HEADER || 8 + length > bytes.length) throw new Error("damaged results file");
  let header;
  try { header = JSON.parse(new TextDecoder().decode(bytes.subarray(8, 8 + length))); } catch { throw new Error("damaged results file"); }
  if (header.schema !== "dentalct-results" || ![1, 2].includes(header.version)) throw new Error("unsupported results file version");
  if (!/^[0-9a-f]{64}$/.test(header.scan?.fingerprint || "") || !isShape(header.teeth?.shape) || (header.pulp && !isShape(header.pulp.shape))) throw new Error("damaged results file");
  const old = header.version === 1, teethBytes = product(header.teeth.shape) * (old ? 1 : 4), pulpBytes = header.pulp ? product(header.pulp.shape) : 0;
  if (teethBytes > MAX_LABELS || pulpBytes > MAX_LABELS || 8 + length + teethBytes + pulpBytes !== bytes.length) throw new Error("damaged results file");
  const start = 8 + length, teeth = bytes.slice(start, start + teethBytes);
  const pulp = header.pulp ? bytes.slice(start + teethBytes, start + teethBytes + pulpBytes) : null;
  return {
    header, fingerprint: header.scan.fingerprint,
    teeth: old ? packLabels(teeth) : fromPlanes(teeth),
    pulp: old && pulp ? pulp.map((v) => v ? 255 : 0) : pulp,
  };
}

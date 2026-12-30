export async function sha256(view) {
  const bytes = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
  return [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// Identifies a scan by geometry plus checksums of five sample slices (for the local result cache).
export async function scanFingerprint(volume, meta) {
  const [z, y, x] = meta.shape, plane = y * x, parts = [meta.shape.join("x"), (meta.spacing_mm || []).join("x")];
  for (const fraction of [0.1, 0.3, 0.5, 0.7, 0.9]) {
    const index = Math.round((z - 1) * fraction);
    parts.push(await sha256(volume.subarray(index * plane, (index + 1) * plane)));
  }
  return sha256(new TextEncoder().encode(parts.join("|")));
}

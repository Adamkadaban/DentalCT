export function decodeMesh(buffer) {
  if (!(buffer instanceof ArrayBuffer) || buffer.byteLength < 8) throw new Error("Invalid surface data");
  const [vertices, faces] = new Uint32Array(buffer, 0, 2);
  if (!vertices || !faces || vertices > 1_000_000 || faces > 2_000_000
      || buffer.byteLength !== 8 + vertices * 12 + faces * 12) {
    throw new Error("Surface dimensions exceed the supported bounds");
  }
  const positions = new Float32Array(buffer, 8, vertices * 3);
  const indices = new Uint32Array(buffer, 8 + vertices * 12, faces * 3);
  for (const value of positions) if (!Number.isFinite(value)) throw new Error("Surface contains invalid coordinates");
  for (const index of indices) if (index >= vertices) throw new Error("Surface contains an invalid triangle");
  return { positions, indices, vertices, faces };
}

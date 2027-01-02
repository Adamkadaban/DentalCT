// Reads a scan off the main thread. The files never leave this worker except as voxels.
import { readScan } from "./formats.mjs?v=20270101d";

onmessage = async ({ data }) => {
  try {
    const files = data.map(({ file, path }) => ({ name: path, bytes: async () => new Uint8Array(await file.arrayBuffer()), head: async () => new Uint8Array(await file.slice(0, 1024).arrayBuffer()) }));
    const { volume, notes, meta } = await readScan(files, (progress) => postMessage({ progress }));
    postMessage({ done: true, meta, notes, vol: volume }, [volume.buffer]);
  } catch (error) { postMessage({ error: error.message || String(error), xray: !!error.xray, many: !!error.many }); }
};

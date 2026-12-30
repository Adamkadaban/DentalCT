# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "scipy>=1.13", "onnxruntime>=1.20"]
# ///
"""Compare tiling strategies for the browser tooth-finding models (accuracy, time, memory).

Mirrors web/autoseg.mjs + web/segment-worker.js: same grids, z-scoring, tile starts and
nearest-centre ownership. Scores each strategy against reference labels from the original
offline nnU-Net runs. Run on dedicated compute; it reads a private scan.
"""

import argparse
import json
import resource
import threading
import time

import numpy as np
import onnxruntime as ort
from scipy.ndimage import map_coordinates


def starts(n, p, step, flush=None, trim=8):
    """Mirror of tileStarts in web/autoseg.mjs (flush: "low"/"high" drops a tile at an empty edge)."""
    if n <= p:
        return [0]
    if flush and n - p <= trim:
        return [0 if flush == "low" else n - p]
    k = int(np.ceil((n - p) / (p * step))) + 1
    return [int(round(i * (n - p) / (k - 1))) for i in range(k)]


def owners(n, p, s):
    out = np.zeros(n, np.int16)
    for c in range(n):
        best, dist = -1, np.inf
        for t, a in enumerate(s):
            if a <= c < a + p and abs(c - (a + (p - 1) / 2)) < dist:
                dist, best = abs(c - (a + (p - 1) / 2)), t
        out[c] = best
    return out


class Peak:
    """Samples resident memory while a block runs (ORT allocates outside Python)."""

    def __enter__(self):
        self.peak, self.stop = 0, False
        def watch():
            while not self.stop:
                with open("/proc/self/status") as f:
                    for line in f:
                        if line.startswith("VmRSS"):
                            self.peak = max(self.peak, int(line.split()[1]) * 1024)
                time.sleep(0.05)
        self.thread = threading.Thread(target=watch, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop = True
        self.thread.join()


def infer(session, image, patch, step, region=None, flush=(None, None, None)):
    """Tile `image` (or only `region` = (origin, size) of it) and return argmax labels."""
    out = np.zeros(image.shape, np.uint8)
    origin, size = region if region else ((0, 0, 0), image.shape)
    sub = image[tuple(slice(o, o + s) for o, s in zip(origin, size))]
    padded = [max(n, p) for n, p in zip(sub.shape, patch)]
    st = [starts(n, p, step, f) for n, p, f in zip(padded, patch, flush)]
    ow = [owners(n, p, s) for n, p, s in zip(padded, patch, st)]
    result = np.zeros(sub.shape, np.uint8)
    tiles = 0
    for a, s0 in enumerate(st[0]):
        for b, s1 in enumerate(st[1]):
            for c, s2 in enumerate(st[2]):
                tile = np.zeros(patch, np.float32)
                part = sub[s0:s0 + patch[0], s1:s1 + patch[1], s2:s2 + patch[2]]
                tile[:part.shape[0], :part.shape[1], :part.shape[2]] = part
                lab = session.run(None, {"image": tile[None, None]})[0][0][:part.shape[0], :part.shape[1], :part.shape[2]]
                mask = (ow[0][s0:s0 + part.shape[0]] == a)[:, None, None] & (ow[1][s1:s1 + part.shape[1]] == b)[None, :, None] & (ow[2][s2:s2 + part.shape[2]] == c)[None, None, :]
                result[s0:s0 + part.shape[0], s1:s1 + part.shape[1], s2:s2 + part.shape[2]][mask] = lab[mask]
                tiles += 1
    out[tuple(slice(o, o + s) for o, s in zip(origin, size))] = result
    return out, tiles


def dice(a, b, labels):
    scores = {}
    for label in labels:
        x, y = a == label, b == label
        total = x.sum() + y.sum()
        if total:
            scores[int(label)] = round(float(2 * (x & y).sum() / total), 4)
    return scores


def resample(volume, coords):
    zz, yy, xx = np.meshgrid(*coords, indexing="ij")
    return map_coordinates(volume, [zz, yy, xx], order=1, mode="nearest").astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", required=True)
    parser.add_argument("--teeth-model", required=True)
    parser.add_argument("--pulp-model", required=True)
    parser.add_argument("--teeth-reference", required=True)
    parser.add_argument("--pulp-reference", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--only", choices=["teeth", "pulp"], default=None)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.enable_cpu_mem_arena = True
    volume = np.load(args.volume, mmap_mode="r").astype(np.float32)
    report = {}

    # Teeth model: 0.5 mm, first-voxel-aligned grid, y/x flipped (RAS).
    f = 0.5 / 0.15
    shape = [int(np.floor((n - 1) / f + 1e-6)) + 1 for n in volume.shape]
    teeth_in = resample(volume, [np.arange(n) * f for n in shape])[:, ::-1, ::-1]
    teeth_in = np.ascontiguousarray((teeth_in - teeth_in.mean()) / teeth_in.std())
    lookup = [np.clip(np.rint(np.arange(n) / f), 0, s - 1).astype(int) for n, s in zip(volume.shape, shape)]
    reference = np.asarray(np.load(args.teeth_reference, mmap_mode="r")[::3, ::3, ::3])
    sample = np.ix_(lookup[0][::3], lookup[1][::3], lookup[2][::3])
    teeth_session = ort.InferenceSession(args.teeth_model, options, providers=["CPUExecutionProvider"])
    best_teeth = None
    if args.only != "pulp":
        # The reference scan has no bone or teeth at the back (low-y) edge, so the browser drops that tile.
        for name, patch, step, flush in [("baseline 64x160x160 s0.5", (64, 160, 160), 0.5, (None, None, None)),
                                          ("edge-aware 64x160x160 s0.5", (64, 160, 160), 0.5, (None, "high", None)),
                                          ("low-memory 32x160x160 s0.5", (32, 160, 160), 0.5, (None, "high", None))]:
            start = time.time()
            with Peak() as peak:
                labels, tiles = infer(teeth_session, teeth_in, patch, step, flush=flush)
            labels = labels[:, ::-1, ::-1]
            scores = dice(labels[sample], reference, range(11, 43))
            canal = dice(labels[sample], reference, [3, 4])
            values = sorted(scores.values())
            report[name] = {"tiles": tiles, "seconds": round(time.time() - start, 1), "peak_rss_gb": round(peak.peak / 2**30, 2),
                            "tooth_dice_median": values[len(values) // 2], "tooth_dice_min": values[0], "canal_dice": canal}
            print(name, report[name], flush=True)
            if name.startswith("baseline"):
                best_teeth = labels
    else:
        best_teeth, _ = infer(teeth_session, teeth_in, (64, 160, 160), 0.5)
        best_teeth = best_teeth[:, ::-1, ::-1]
    del teeth_session

    if args.only == "teeth":
        print(json.dumps(report, indent=1))
        return
    # Pulp model: 0.3 mm, centre-aligned grid, no flip.
    pshape = [int(np.round(n * 0.15 / 0.3)) for n in volume.shape]
    pulp_in = resample(volume, [(np.arange(N) + 0.5) * n / N - 0.5 for n, N in zip(volume.shape, pshape)])
    pulp_in = np.ascontiguousarray((pulp_in - pulp_in.mean()) / pulp_in.std())
    plookup = [np.clip(np.rint((np.arange(n) + 0.5) * N / n - 0.5), 0, N - 1).astype(int) for n, N in zip(volume.shape, pshape)]
    psample = np.ix_(plookup[0][::3], plookup[1][::3], plookup[2][::3])
    preference = np.asarray(np.load(args.pulp_reference, mmap_mode="r")[::3, ::3, ::3])
    # Region: teeth bounding box (teeth-model grid) mapped to the pulp grid, plus 3 mm.
    tooth = (best_teeth >= 11) & (best_teeth <= 42)
    idx = np.nonzero(tooth)
    lo = [int(np.floor(i.min() * 0.5 / 0.3)) - 10 for i in idx]
    hi = [int(np.ceil((i.max() + 1) * 0.5 / 0.3)) + 10 for i in idx]
    lo = [max(0, v) for v in lo]
    hi = [min(n, v) for v, n in zip(hi, pshape)]
    region = (lo, [h - l for l, h in zip(lo, hi)])
    report["pulp_region"] = {"origin": lo, "size": region[1], "fraction": round(float(np.prod(region[1]) / np.prod(pshape)), 3)}
    pulp_session = ort.InferenceSession(args.pulp_model, options, providers=["CPUExecutionProvider"])
    for name, patch, step, crop in [("baseline 80x160x192 s1", (80, 160, 192), 1.0, None), ("crop 80x160x192 s1", (80, 160, 192), 1.0, region),
                                    ("crop 48x160x192 s1", (48, 160, 192), 1.0, region), ("crop 80x160x192 s0.5", (80, 160, 192), 0.5, region)]:
        start = time.time()
        with Peak() as peak:
            labels, tiles = infer(pulp_session, pulp_in, patch, step, crop)
        report[name] = {"tiles": tiles, "seconds": round(time.time() - start, 1), "peak_rss_gb": round(peak.peak / 2**30, 2),
                        "pulp_dice": dice(labels[psample], preference, [1])}
        print(name, report[name], flush=True)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

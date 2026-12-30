"""Serve the segmentation lab and its private, local experiment artifacts."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import mimetypes
import re
import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NATIVE_REQUESTS = threading.BoundedSemaphore(2)


def native_crop(data_dir: Path, volume_path: Path, tooth: int) -> bytes:
    if not 1 <= tooth <= 32:
        raise ValueError("Tooth number must be between 1 and 32")
    manifest_path = data_dir / "details" / f"tooth-{tooth}" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    shape, origin = manifest["shape"], manifest["origin_zyx"]
    if not isinstance(shape, list) or not isinstance(origin, list) or len(shape) != 3 or len(origin) != 3 or any(
        type(value) is not int for value in shape + origin
    ):
        raise ValueError("Invalid native crop geometry")
    if any(n <= 0 for n in shape) or any(start < 0 for start in origin):
        raise ValueError("Native crop dimensions must be positive and origin nonnegative")
    if shape[0] * shape[1] * shape[2] > 8_000_000:
        raise ValueError("Native crop exceeds the bounded viewer limit")
    volume = np.load(volume_path, mmap_mode="r", allow_pickle=False)
    if volume.dtype != np.int16 or list(volume.shape) != manifest["native_source_shape"]:
        raise ValueError("Native source does not match the detail manifest")
    if any(start + n > full for start, n, full in zip(origin, shape, volume.shape)):
        raise ValueError("Native crop falls outside the source")
    slices = tuple(slice(start, start + n) for start, n in zip(origin, shape))
    body = np.ascontiguousarray(volume[slices], dtype="<i2").tobytes()
    if hashlib.sha256(body).hexdigest() != manifest["native_sha256"]:
        raise ValueError("Native pixels differ from the source used for these masks")
    return body


def resolve_asset(path: str, data_dir: Path, root: Path = ROOT) -> Path | None:
    path = unquote(urlsplit(path).path)
    if path == "/":
        path = "/index.html"
    if path.startswith("/experiments/"):
        base, relative = data_dir, path.removeprefix("/experiments/")
    elif path.startswith("/vendor/"):
        base = root / "node_modules" / "three"
        relative = path.removeprefix("/vendor/")
    else:
        base, relative = root / "lab", path.lstrip("/")
    base = base.resolve()
    candidate = (base / relative).resolve()
    if not candidate.is_relative_to(base) or not candidate.is_file():
        return None
    return candidate


class LabHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, data_dir: Path, volume_path: Path = ROOT / "data" / "volume.npy", **kwargs):
        self.data_dir = data_dir
        self.volume_path = volume_path
        super().__init__(*args, **kwargs)

    def send_asset(self, body, content_type, compressed=False):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if compressed:
            self.send_header("Content-Encoding", "gzip")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        host = self.headers.get("Host", "").partition(":")[0]
        if host not in ("127.0.0.1", "localhost"):
            self.send_error(403, "Use a localhost address")
            return
        requested = unquote(urlsplit(self.path).path)
        match = re.fullmatch(r"/native/tooth-([1-9]|[12][0-9]|3[0-2])\.raw", requested)
        if match:
            try:
                with NATIVE_REQUESTS:
                    body = gzip.compress(native_crop(self.data_dir, self.volume_path, int(match[1])), compresslevel=1)
            except FileNotFoundError:
                self.send_error(404, "Native source or tooth detail is missing")
                return
            except (ValueError, KeyError) as error:
                self.send_error(422, str(error))
                return
            self.send_asset(body, "application/octet-stream", compressed=True)
            return
        path = resolve_asset(self.path, self.data_dir)
        if path is None:
            self.send_error(404, "Lab asset not found")
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name.removesuffix(".gz"))[0] or "application/octet-stream"
        self.send_asset(body, content_type, compressed=path.suffix == ".gz")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "experiments")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--volume", type=Path, default=ROOT / "data" / "volume.npy")
    args = parser.parse_args()
    if not (args.data / "index.json").is_file():
        parser.error(f"No experiment index.json in {args.data}")
    if not (ROOT / "node_modules" / "three" / "build" / "three.module.js").is_file():
        parser.error("Three.js is missing; run npm install first")
    handler = partial(LabHandler, data_dir=args.data.resolve(), volume_path=args.volume.resolve())
    print(f"Segmentation lab: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()

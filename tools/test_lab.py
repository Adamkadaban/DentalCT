"""Small synthetic checks; no patient data is used."""

import gzip
import hashlib
import json
import tempfile
import threading
import unittest
from functools import partial
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np

from dentalct.lab import LabHandler, native_crop, resolve_asset
from pack_lab import pack


class AssetTests(unittest.TestCase):
    def test_native_crop_preserves_source_pixels_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            detail = data / "details" / "tooth-31"
            detail.mkdir(parents=True)
            source = np.arange(6 * 7 * 8, dtype=np.int16).reshape(6, 7, 8)
            volume = root / "source.npy"
            np.save(volume, source)
            expected = source[1:4, 2:6, 1:6].astype("<i2").tobytes()
            manifest = {
                "shape": [3, 4, 5], "origin_zyx": [1, 2, 1],
                "native_source_shape": list(source.shape),
                "native_sha256": hashlib.sha256(expected).hexdigest(),
            }
            path = detail / "manifest.json"
            path.write_text(json.dumps(manifest))
            self.assertEqual(native_crop(data, volume, 31), expected)
            source[2, 3, 4] += 1
            np.save(volume, source)
            with self.assertRaisesRegex(ValueError, "pixels differ"):
                native_crop(data, volume, 31)
            manifest["origin_zyx"] = [5, 6, 7]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "outside"):
                native_crop(data, volume, 31)
            manifest["shape"] = [500, 500, 500]
            path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "bounded"):
                native_crop(data, volume, 31)

    def test_assets_and_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "private"
            data.mkdir()
            (data / "manifest.json").write_text("{}")
            (root / "outside.json").write_text("private")
            self.assertEqual(
                resolve_asset("/experiments/manifest.json?v=1", data, root),
                data / "manifest.json",
            )
            for url in (
                "/experiments/../outside.json",
                "/experiments/%2e%2e/outside.json",
                "/experiments/%2foutside.json",
                "/experiments/missing.raw",
            ):
                with self.subTest(url=url):
                    self.assertIsNone(resolve_asset(url, data, root))

    def test_symlinks_cannot_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "private"
            data.mkdir()
            (root / "outside.raw").write_bytes(b"private")
            (data / "escaped.raw").symlink_to(root / "outside.raw")
            self.assertIsNone(resolve_asset("/experiments/escaped.raw", data, root))

    def test_packed_assets_are_lossless_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            original = bytes(range(256)) * 4
            (data / "volume.raw").write_bytes(original)
            (data / "mask.raw").write_bytes(original[::-1])
            manifest = {
                "volume": "volume.raw", "context": None,
                "methods": [{"labels": "mask.raw", "segments": []}],
            }
            (data / "manifest.json").write_text(json.dumps(manifest))
            pack(data)
            pack(data)
            stored = json.loads((data / "manifest.json").read_text())
            self.assertEqual(stored["volume"], "volume.raw.gz")
            self.assertEqual(gzip.decompress((data / stored["volume"]).read_bytes()), original)
            self.assertEqual(gzip.decompress((data / stored["methods"][0]["labels"]).read_bytes()), original[::-1])

    def test_packer_keeps_native_endpoint_and_packs_anatomy(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            (data / "anatomy.raw").write_bytes(b"primary")
            (data / "alternate.raw").write_bytes(b"alternate")
            manifest = {
                "volume": "/native/tooth-31.raw", "methods": [],
                "anatomy": {
                    "labels": "anatomy.raw", "segments": [],
                    "alternatives": [{"labels": "alternate.raw", "segments": []}],
                },
            }
            (data / "manifest.json").write_text(json.dumps(manifest))
            pack(data)
            pack(data)
            stored = json.loads((data / "manifest.json").read_text())
            self.assertEqual(stored["volume"], "/native/tooth-31.raw")
            self.assertEqual(stored["anatomy"]["labels"], "anatomy.raw.gz")
            self.assertEqual(gzip.decompress((data / "alternate.raw.gz").read_bytes()), b"alternate")

    def test_private_asset_headers_and_host_restriction(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            payload = b"synthetic volume"
            (data / "volume.raw.gz").write_bytes(gzip.compress(payload))
            server = ThreadingHTTPServer(("127.0.0.1", 0), partial(LabHandler, data_dir=data))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            connection = HTTPConnection("127.0.0.1", server.server_port, timeout=3)
            try:
                connection.request("GET", "/experiments/volume.raw.gz")
                response = connection.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(response.getheader("Cache-Control"), "no-store")
                self.assertEqual(response.getheader("Content-Encoding"), "gzip")
                self.assertIn("connect-src 'self'", response.getheader("Content-Security-Policy"))
                self.assertEqual(gzip.decompress(response.read()), payload)
                connection.request("GET", "/experiments/volume.raw.gz", headers={"Host": "untrusted.example"})
                response = connection.getresponse()
                self.assertEqual(response.status, 403)
                response.read()
            finally:
                connection.close()
                server.shutdown()
                server.server_close()
                thread.join()


if __name__ == "__main__":
    unittest.main()

"""Compress private lab arrays/surfaces without changing their decoded bytes."""

import argparse
import gzip
import json
from pathlib import Path


def pack(directory):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())

    def asset(name):
        if name.startswith("/native/"):
            return name
        if name.endswith(".gz"):
            return name
        path = directory / name
        compressed = path.with_name(path.name + ".gz")
        with path.open("rb") as source, gzip.open(compressed, "wb", compresslevel=6) as target:
            while chunk := source.read(1024 * 1024):
                target.write(chunk)
        path.unlink()
        return compressed.name

    manifest["volume"] = asset(manifest["volume"])
    if manifest.get("context"):
        manifest["context"]["file"] = asset(manifest["context"]["file"])
    for method in manifest["methods"]:
        method["labels"] = asset(method["labels"])
        for segment in method["segments"]:
            if segment.get("mesh"):
                segment["mesh"]["file"] = asset(segment["mesh"]["file"])
    anatomy = manifest.get("anatomy")
    if anatomy:
        anatomy["labels"] = asset(anatomy["labels"])
        for segment in anatomy["segments"]:
            if segment.get("mesh"):
                segment["mesh"]["file"] = asset(segment["mesh"]["file"])
        for alternative in anatomy.get("alternatives", []):
            alternative["labels"] = asset(alternative["labels"])
            for segment in alternative["segments"]:
                if segment.get("mesh"):
                    segment["mesh"]["file"] = asset(segment["mesh"]["file"])
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    pack(parser.parse_args().directory)

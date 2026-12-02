#!/usr/bin/env python3
"""Stage the official revision-pinned RNAtranslator checkpoint on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

REPO = "SobhanShukueian/rnatranslator"
REVISION = "0d8670c0b182dde128ba734dd19abc7957479b57"
WEIGHT_SHA256 = "b88ee67eb582db1b87c9dd41c7df69af5c4868a6f9b36f2048c9444cd361ac9c"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("checkpoints/rnatranslator"))
    args = p.parse_args()
    url = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    metadata = json.load(urllib.request.urlopen(url, timeout=60))
    if metadata["sha"] != REVISION:
        raise ValueError("Unexpected upstream revision")
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for item in metadata["siblings"]:
        name = item["rfilename"]
        if name == ".gitattributes":
            continue
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("Unsafe upstream path")
        dest = args.output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        if not dest.exists():
            partial = dest.with_suffix(dest.suffix + ".partial")
            with urllib.request.urlopen(source, timeout=60) as response, partial.open("wb") as out:
                while block := response.read(4 * 1024 * 1024):
                    out.write(block)
            partial.rename(dest)
        data = dest.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        if len(data) != item["size"]:
            raise ValueError("Unexpected size: " + name)
        if "lfs" in item:
            if sha != item["lfs"]["sha256"]:
                raise ValueError("Unexpected LFS checksum: " + name)
        else:
            blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
            if blob != item["blobId"]:
                raise ValueError("Unexpected Git blob checksum: " + name)
        if name == "model.safetensors" and sha != WEIGHT_SHA256:
            raise ValueError("Checkpoint does not match reviewed checksum")
        records.append(dict(file=name, bytes=len(data), sha256=sha, url=source))
        print(name, len(data), sha, flush=True)
    (args.output / "provenance.json").write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "license": "CC-BY-NC-SA-2.0",
        "files": records,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()

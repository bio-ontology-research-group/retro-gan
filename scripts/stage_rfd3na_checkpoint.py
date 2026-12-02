"""Stage the pristine official RFD3NA checkpoint without modifying existing files."""
import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

URL = "https://files.ipd.uw.edu/pub/rfdiffusion3na/rfd3na-1190.ckpt"
SIZE = 2690139762
REVISION = "1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "rfd3na-1190.ckpt"
    if target.exists():
        raise FileExistsError(f"Pristine target already exists; verify manifest separately: {target}")
    part = target.with_suffix(".ckpt.part")
    digest = hashlib.sha256()
    n = 0
    with urllib.request.urlopen(URL, timeout=180) as src, part.open("xb") as dst:
        while chunk := src.read(8 * 1024 * 1024):
            dst.write(chunk)
            digest.update(chunk)
            n += len(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    if n != SIZE:
        raise ValueError(f"Checkpoint byte count {n} differs from expected {SIZE}; partial retained")
    part.rename(target)
    target.chmod(0o444)
    shutil.copyfile(args.source / "LICENSE.md", args.output / "LICENSE.md")
    manifest = {"source_url": URL, "bytes": n, "sha256": digest.hexdigest(),
                "foundry_revision": REVISION, "license": "BSD-3-Clause",
                "upstream_checksum_available": False, "pristine_baseline": True,
                "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()

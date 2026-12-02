"""Fetch the released, checksum-pinned PADLOC/Mestre retron covariance models."""

import argparse
import json
from pathlib import Path

from .pipeline import fetch_source


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/reference/rna_models"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    manifest = json.loads(Path(__file__).with_name("rna_model_sources.json").read_text())
    for source in manifest["files"]:
        fetch_source({**source, "name": source["path"]}, args.output / source["path"], offline=args.offline)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"commit": manifest["commit"], "models": sum(x["path"].endswith(".cm") for x in manifest["files"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()

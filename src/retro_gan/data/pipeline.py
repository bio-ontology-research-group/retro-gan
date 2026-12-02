"""Reproducible acquisition and normalization of the first public datasets."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import urllib.request

from .importers import census_records, retdnn_records
from .schema import validate_record, write_jsonl


def fetch_source(source, destination, offline=False):
    """Download atomically and require the reviewed SHA-256 before accepting bytes."""
    destination = Path(destination)
    if destination.exists():
        content = destination.read_bytes()
        if hashlib.sha256(content).hexdigest() != source["sha256"]:
            raise ValueError(f"cached source checksum mismatch: {destination}")
        return {**source, "status": "verified_cache"}
    if offline:
        raise FileNotFoundError(f"offline source missing: {destination}")
    request = urllib.request.Request(source["url"], headers={"User-Agent": "retro-gan-public-data/0.1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != source["sha256"]:
        raise ValueError(f"download checksum mismatch for {source['name']}; source update needs review")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    temporary.write_bytes(content)
    temporary.replace(destination)
    return {**source, "status": "downloaded_and_verified"}


def normalize(raw_directory, output_directory):
    raw, output = Path(raw_directory), Path(output_directory)
    rows = list(census_records(raw / "census_retrondb.csv", raw / "mestre_1928_refs.fasta", raw / "census_full_proteins.fasta"))
    pairs = [row for row in rows if row["rt_sequence"] and row["rna_sequence"]]
    candidates = [row for row in rows if not (row["rt_sequence"] and row["rna_sequence"])]
    for row in pairs:
        validate_record(row, require_pair=True)
    full = [row for row in pairs if row["full_length_known"]]
    activity = [row for partition in ["train", "valid", "test"]
                for row in retdnn_records(raw / f"retdnn_{partition}.csv", partition)]
    identifiers = [row["pair_id"] for row in rows + activity]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("duplicate pair_id across natural records and activity records")
    for name, contents in [("natural_pairs", pairs), ("natural_pairs_full_length", full),
                           ("candidates", candidates), ("activity", activity)]:
        write_jsonl(output / f"{name}.jsonl", contents)
    summary = {
        "schema_version": 1, "census_rows": len(rows), "natural_pairs": len(pairs),
        "full_length_pairs": len(full), "candidates_missing_partner": len(candidates),
        "protein_scopes": dict(Counter(row["protein_scope"] for row in pairs)),
        "unique_rt_sequences": len({row["rt_sha256"] for row in pairs}),
        "unique_rna_sequences": len({row["rna_sha256"] for row in pairs}),
        "unique_pairs": len({(row["rt_sha256"], row["rna_sha256"]) for row in pairs}),
        "rna_families": dict(Counter(row["rna_family"] or "unknown" for row in pairs)),
        "retdnn_activity_records": len(activity),
        "published_activity_partitions": dict(Counter(row["published_partition"] for row in activity)),
        "limitations": ["Natural pairs are associations, not measured binding positives.",
                        "Reference RT regions are not known to be full-length proteins.",
                        "Published RNA boundaries have not been independently validated.",
                        "Published retDNN partitions are retained as provenance, not endorsed as leakage-free.",
                        "Missing pair edges are unmeasured, never confirmed negatives."],
    }
    summary["files"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in sorted(output.glob("*.jsonl"))}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--offline", action="store_true", help="Only verify cached reviewed sources")
    parser.add_argument("--normalize-only", action="store_true")
    args = parser.parse_args(argv)
    raw = args.data_dir / "raw"
    sources = json.loads(Path(__file__).with_name("sources.json").read_text())
    manifest = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "sources": []}
    if not args.normalize_only:
        for source in sources:
            manifest["sources"].append(fetch_source(source, raw / source["name"], offline=args.offline))
        (args.data_dir / "source_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(normalize(raw, args.data_dir / "processed"), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

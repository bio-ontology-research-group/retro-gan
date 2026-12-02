"""Bounded recovery from published PADLOC RefSeq results, separate from seed data.

This is a selected convenience pilot, not a random or exhaustive RefSeq sample.
CM-matched regions are not asserted to be complete precursor transcripts.
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import urllib.parse
import urllib.request

from .schema import normalize_sequence, sequence_hash, validate_record, write_jsonl

# Public result pages located during a targeted search for published CM names.
RESULT_IDS = [
    "53bdc69910b8f4178ec216a8b88ce947a33ae041cd1436c0df854d017341d931",
    "3de8022da862a2abdf0920b112f4ef3e73ce281d53a1a6668bcd26be0c964f97",
    "d7f2c5aaa7432748dd91f848fe9fd857c8de287d2654943120616b1f1afa990f",
    "ff70855d8cddec94519fcc16cf665a73e276478dd0c98d7ba1830267ffeaee2a",
    "825bb92bf6d9faa5826b3b7641782106a6590321b770d01c13097bc49ae6631e",
    "ad69ad8fea4c192fa66cfc2356dbf7b985221e5ca1f4914dc775a9fb1dc5d7c5",
    "ae7b04bc5301e5e550d41af0752d428228527c075470086833c9fa32a4adeff8",
    "cf108191c7220728b753a368103034242760fe2f9105673e7874323d2cb2a70e",
    "89683ce81b29372b53481ceb09420c3bf0e1d901b95ad9d5cadbecb0f9bebb6b",
    "03b8dc3602e98199985f9085b1cf0f081f491517365c668a9d1caf4690fb768d",
]


def published_pairs(rows, max_distance=10000):
    groups = defaultdict(list)
    for row in rows:
        if row["system"].startswith("retron_"):
            groups[row["seqid"], row["system.number"], row["system"]].append(row)
    pairs, excluded = [], []
    for key, group in groups.items():
        rt = [row for row in group if row["protein.name"].startswith("RT_")]
        rna = [row for row in group if row["protein.name"] == "msr-msd"]
        reason = None
        if len(rt) != 1 or len(rna) != 1:
            reason = "requires_exactly_one_RT_and_one_RNA_in_published_system"
        else:
            protein, transcript = rt[0], rna[0]
            if protein["strand"] != transcript["strand"] or protein["strand"] not in {"+", "-"}:
                reason = "opposite_or_unknown_strands"
            elif protein["target.name"] in {"NA", "-", ""}:
                reason = "missing_protein_accession"
            else:
                a, b = int(protein["start"]), int(protein["end"])
                c, d = int(transcript["start"]), int(transcript["end"])
                scores = [float(transcript["domain.iE.value"]), float(protein["domain.iE.value"])]
                if not all(math.isfinite(x) and x >= 0 for x in scores):
                    reason = "invalid_significance_values"
                elif not (1 <= a <= b and 1 <= c <= d):
                    reason = "invalid_coordinates"
                elif max(0, max(a, c) - min(b, d) - 1) > max_distance:
                    reason = "RNA_farther_than_allowed_from_RT"
                elif float(transcript["domain.iE.value"]) > 0.01:
                    reason = "RNA_match_above_pilot_Evalue_threshold"
                elif float(protein["domain.iE.value"]) > 1e-10:
                    reason = "RT_match_above_pilot_Evalue_threshold"
        if reason:
            excluded.append({"group": list(key), "reason": reason})
        else:
            pairs.append((protein, transcript))
    return pairs, excluded


def sequence_from_fasta(content):
    text = content.decode("ascii")
    if not text.startswith(">") or text.count(">") != 1:
        raise ValueError("expected exactly one FASTA sequence")
    header, *lines = text.splitlines()
    return header[1:], "".join(lines).strip().upper()


def reverse_complement(sequence):
    return sequence.translate(str.maketrans("ACGTRYSWKMBDHVN", "TGCAYRSWMKVHDBN"))[::-1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/padloc_pilot"))
    parser.add_argument("--limit-pages", type=int, default=10)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.limit_pages <= len(RESULT_IDS):
        parser.error("page limit must be between 1 and 10")
    raw = args.output / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "source_manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": []}
    checked = {row["path"]: row for row in previous["files"]}
    reviewed = json.loads(Path(__file__).with_name("padloc_sources.json").read_text())
    checked.update({row["path"]: row for row in reviewed["files"]})
    files, failures, records, exclusions, pages = [], [], [], [], []

    def fetch(url, name):
        path = raw / name
        if path.exists():
            data = path.read_bytes()
            if name in checked and hashlib.sha256(data).hexdigest() != checked[name]["sha256"]:
                raise ValueError("cached source changed: " + name)
        elif args.offline:
            raise FileNotFoundError(name)
        else:
            with urllib.request.urlopen(url, timeout=20) as response:
                data = response.read()
            if name in checked and hashlib.sha256(data).hexdigest() != checked[name]["sha256"]:
                raise ValueError("download differs from reviewed source: " + name)
            path.write_bytes(data)
        entry = {"path": name, "url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        if not any(f["path"] == name for f in files):
            files.append(entry)
        return data, entry

    for result_id in RESULT_IDS[:args.limit_pages]:
        page_url = "https://padloc.otago.ac.nz/padloc/refseq/" + result_id
        csv_url = f"https://padloc.otago.ac.nz/static/results/csv/{result_id}_padloc.csv"
        try:
            html, page_prov = fetch(page_url, result_id + ".html")
            assembly = re.search(r"Accession:.*?(GCF_\d+\.\d+)", html.decode(), re.S)
            if not assembly:
                raise ValueError("assembly accession absent from result page")
            data, csv_prov = fetch(csv_url, result_id + ".csv")
            rows = list(csv.DictReader(io.StringIO(data.decode())))
            pairs, skipped = published_pairs(rows)
            exclusions.extend({"result_id": result_id, **row} for row in skipped)
            pages.append({"result_id": result_id, "assembly_accession": assembly[1], "result_rows": len(rows), "eligible_systems": len(pairs)})
            for protein, transcript in pairs:
                try:
                    accession = protein["target.name"]
                    protein_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode({"db": "protein", "id": accession, "rettype": "fasta", "retmode": "text"})
                    protein_bytes, protein_prov = fetch(protein_url, accession + ".faa")
                    header, sequence = sequence_from_fasta(protein_bytes)
                    if header.split()[0] != accession:
                        raise ValueError("returned protein accession differs from requested version")
                    start, end = int(transcript["start"]), int(transcript["end"])
                    rna_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urllib.parse.urlencode({"db": "nuccore", "id": transcript["seqid"], "seq_start": start, "seq_stop": end, "strand": 1, "rettype": "fasta", "retmode": "text"})
                    nucleotide_bytes, rna_prov = fetch(rna_url, f"{transcript['seqid']}_{start}_{end}.fna")
                    nucleotide_header, dna = sequence_from_fasta(nucleotide_bytes)
                    if not nucleotide_header.startswith(transcript["seqid"] + ":") or len(dna) != end - start + 1:
                        raise ValueError("nucleotide accession/interval length mismatch")
                    if transcript["strand"] == "-":
                        dna = reverse_complement(dna)
                    rna = normalize_sequence(dna, "rna")
                    rt = normalize_sequence(sequence, "protein")
                    partial = "partial" in header.lower()
                    identity = f"{result_id}:{protein['seqid']}:{protein['system.number']}:{protein['system']}"
                    record = {
                        "schema_version": 1, "pair_id": "padloc:" + hashlib.sha256(identity.encode()).hexdigest()[:24],
                        "source_release": "PADLOC-v2.0.0_DB-v2.0.0_RefSeq209_2023-10-25", "source_record_id": identity,
                        "source_url": page_url, "assembly_accession": assembly[1], "contig_id": transcript["seqid"],
                        "rt_accession": accession, "rt_sequence": rt, "rna_sequence": rna,
                        "rt_sha256": sequence_hash(rt), "rna_sha256": sequence_hash(rna),
                        "protein_scope": "accession_partial_protein" if partial else "accession_full_protein", "full_length_known": not partial,
                        "protein_annotation": header, "rna_scope": "cm_matched_region",
                        "rt_clade": None, "rna_family": transcript["hmm.name"], "system_type": transcript["system"],
                        "rt_coordinates": {"start": int(protein["start"]), "end": int(protein["end"]), "strand": protein["strand"], "convention": "1based_inclusive"},
                        "rna_coordinates": {"start": start, "end": end, "strand": transcript["strand"], "convention": "1based_inclusive"},
                        "boundary_confidence": "published_CM_match_not_complete_precursor_validation",
                        "evidence_type": "genomic_association", "pairing_evidence": "single_RT_single_CM_RNA_in_same_published_PADLOC_system_contig_and_strand",
                        "assay_endpoint": None, "assay_context": None, "measurement": None, "alternative_partner_status": "unmeasured",
                        "rt_cluster": None, "rna_cluster": None, "locus_cluster": None, "split": None,
                        "annotation_scores": {"rna_cm_model": transcript["hmm.name"], "rna_evalue_as_reported": float(transcript["domain.iE.value"]), "rt_hmm_model": protein["hmm.name"], "rt_domain_evalue": float(protein["domain.iE.value"]), "rt_target_coverage": float(protein["target.coverage"]), "rt_hmm_coverage": float(protein["hmm.coverage"])},
                        "provenance": [page_prov, csv_prov, protein_prov, rna_prov],
                    }
                    records.append(validate_record(record, require_pair=True))
                except Exception as error:
                    failures.append({"result_id": result_id, "protein": protein["target.name"], "error": str(error)})
        except Exception as error:
            failures.append({"result_id": result_id, "error": str(error)})
    if failures:
        # Never replace a verified dataset or its manifest with a partial run.
        raise RuntimeError("PADLOC import failed; existing outputs preserved: " + json.dumps(failures))
    write_jsonl(args.output / "pairs.jsonl", records)
    manifest = {"retrieved_at": datetime.now(timezone.utc).isoformat(), "source_release": "PADLOC RefSeq209 results,25October2023", "files": files}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    summary = {"selected_pages": pages, "n_pairs": len(records), "n_unique_rt": len({r["rt_sha256"] for r in records}), "n_unique_rna": len({r["rna_sha256"] for r in records}), "n_nonpartial_accession_proteins": sum(r["full_length_known"] for r in records), "rna_models": sorted({r["rna_family"] for r in records}), "exclusions": exclusions, "failures": failures, "selection": "bounded_search_discovered_convenience_sample_not_random_or_exhaustive", "rna_scope": "CM_matched_regions_not_validated_complete_precursors"}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

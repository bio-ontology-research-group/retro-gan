"""Import published records without manufacturing partners or negative labels."""

import csv
import hashlib
from pathlib import Path

from .schema import normalize_sequence, sequence_hash, validate_record

CENSUS_COMMIT = "1953c131cd0d91b79911913a8c4df0800236a647"
RETDNN_COMMIT = "e82a3f678ebeb09a21370bc8d5d4fc8113664ba3"
CENSUS_URL = f"https://raw.githubusercontent.com/Shipman-Lab/Retron-Census/{CENSUS_COMMIT}/retrondb_for_RTDNA_census.csv"
REFERENCE_URL = "https://zenodo.org/records/23235777/files/mestre_1928_refs.fasta?download=1"


def read_fasta(path):
    """Yield complete header and normalized protein sequence, rejecting duplicate IDs."""
    seen = set()
    header = None
    chunks = []
    with Path(path).open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, normalize_sequence("".join(chunks), "protein")
                header = line[1:]
                identifier = header.split()[0]
                if identifier in seen:
                    raise ValueError(f"duplicate FASTA identifier: {identifier}")
                seen.add(identifier)
                chunks = []
            else:
                if header is None:
                    raise ValueError("sequence before FASTA header")
                chunks.append(line)
    if header is not None:
        yield header, normalize_sequence("".join(chunks), "protein")


def source_entry(path, url):
    return {"file": Path(path).name, "url": url,
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def census_records(csv_path, reference_path, full_protein_path=None):
    """Join exact accessions only; reference segments never become full RT labels."""
    references = {}
    for header, sequence in read_fasta(reference_path):
        if "|" not in header:
            raise ValueError(f"unexpected reference header: {header}")
        accession = header.split("|", 1)[1].split()[0]
        if accession in references and references[accession] != sequence:
            raise ValueError(f"conflicting reference accession: {accession}")
        references[accession] = sequence
    full = {}
    if full_protein_path and Path(full_protein_path).exists():
        full = {header.split()[0]: (sequence, header)
                for header, sequence in read_fasta(full_protein_path)}
    provenance = [source_entry(csv_path, CENSUS_URL), source_entry(reference_path, REFERENCE_URL)]
    if full:
        provenance.append(source_entry(full_protein_path, "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=protein"))
    with Path(csv_path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        expected = {"accesion", "ncRNA", "rt/clade", "msr/msd familiy", "retron (sub)"}
        if not expected.issubset(reader.fieldnames or []):
            raise ValueError("unrecognized census columns")
        for index, row in enumerate(reader, 1):
            accession = row["accesion"].strip()
            reference = references.get(accession)
            recovered = full.get(accession)
            if reference and recovered and reference not in recovered[0]:
                raise ValueError(f"recovered accession conflicts with reference RT region: {accession}")
            rt = recovered[0] if recovered else reference
            rna = normalize_sequence(row["ncRNA"], "rna")
            record = {
                "schema_version": 1, "pair_id": f"mestre-census:{row.get('_id') or index}",
                "source_release": f"Retron-Census@{CENSUS_COMMIT}",
                "source_record_id": row.get("_id") or str(index), "source_url": CENSUS_URL,
                "rt_accession": accession, "rt_sequence": rt, "rna_sequence": rna,
                "rt_sha256": sequence_hash(rt), "rna_sha256": sequence_hash(rna),
                "protein_scope": ("accession_partial_protein" if "partial" in recovered[1].lower() else "accession_full_protein") if recovered else "reference_rt_region_unverified_full_length" if reference else "missing",
                "full_length_known": bool(recovered and "partial" not in recovered[1].lower()),
                "protein_annotation": recovered[1] if recovered else None,
                "reference_region_matches_full": reference in recovered[0] if reference and recovered else None,
                "rna_scope": "published_ncRNA" if rna else "missing",
                "rt_clade": row["rt/clade"] or None,
                "rna_family": row["msr/msd familiy"] or None,
                "system_type": row["retron (sub)"] or None,
                "retron_name": row.get("retron name") or None,
                "host_taxonomy": {key: row.get(key) or None for key in ["taxon code", "species/strain", "domain", "phylum", "class", "order", "family", "genus"]},
                "boundary_confidence": "published_annotation_not_independently_validated" if rna else "missing",
                "evidence_type": "genomic_association", "pairing_evidence": "published_accession_to_ncRNA_mapping",
                "assay_endpoint": None, "assay_context": None, "measurement": None,
                "alternative_partner_status": "unmeasured", "assembly_accession": None,
                "contig_id": None, "rt_coordinates": None, "rna_coordinates": None,
                "rt_cluster": None, "rna_cluster": None, "locus_cluster": None, "split": None,
                "provenance": provenance,
            }
            yield validate_record(record)


def retdnn_records(csv_path, published_partition):
    """Keep fixed-Eco1 RNA activity data separate; no fabricated RT sequence."""
    url = f"https://raw.githubusercontent.com/Shipman-Lab/retron_ncRNA_ML_libraries/{RETDNN_COMMIT}/Fig2_machine_learning/data/{published_partition}.csv"
    provenance = [source_entry(csv_path, url)]
    with Path(csv_path).open(newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle), 1):
            rna = normalize_sequence(row["ncRNA"], "rna")
            score_name = "Score (enrichment/depletion relative to mean wt, wt=100)"
            record = {
                "schema_version": 1, "pair_id": f"retDNN:{published_partition}:{row.get('') or index}",
                "source_release": f"retDNN@{RETDNN_COMMIT}", "source_record_id": row.get("") or str(index),
                "source_url": url, "rt_sequence": None, "rna_sequence": rna,
                "rt_sha256": None, "rna_sha256": sequence_hash(rna),
                "protein_scope": "fixed_Eco1_not_sequence_resolved", "full_length_known": False,
                "rna_scope": "experimental_variant", "rt_clade": None, "rna_family": "Eco1",
                "system_type": None, "evidence_type": "measured_activity",
                "pairing_evidence": "fixed_Eco1_experimental_context", "boundary_confidence": "published_construct",
                "assay_endpoint": "msDNA_production_enrichment", "assay_context": {"rt_system": "Eco1", "host": "Escherichia coli", "sublibrary": row.get("Sublibrary"), "synthesis": row.get("synthesis")},
                "measurement": {"value": float(row[score_name]), "units": "relative_to_wild_type_100", "sd": float(row["SD"]) if row.get("SD") else None, "n": int(row["N"]) if row.get("N") else None, "published_score": float(row["score"]), "published_scoreINT": float(row["scoreINT"])},
                "alternative_partner_status": "unmeasured", "rt_cluster": "fixed_Eco1",
                "rna_cluster": None, "locus_cluster": None, "split": None,
                "published_partition": published_partition, "provenance": provenance,
            }
            yield validate_record(record)

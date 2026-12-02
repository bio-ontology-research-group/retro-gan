"""Small explicit record contract: genomic pairing does not imply measured binding."""

import hashlib
import json
import math
from pathlib import Path

RNA_ALPHABET = frozenset("ACGUNRYSWKMBDHV")
PROTEIN_ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWYBXZJUO")


def sequence_hash(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest() if sequence else None


def normalize_sequence(sequence, molecule):
    sequence = "".join((sequence or "").split()).upper()
    if not sequence:
        return None
    if molecule == "rna":
        sequence = sequence.replace("T", "U")
        alphabet = RNA_ALPHABET
    elif molecule == "protein":
        sequence = sequence.removesuffix("*")
        alphabet = PROTEIN_ALPHABET
    else:
        raise ValueError("molecule must be rna or protein")
    invalid = set(sequence) - alphabet
    if invalid:
        raise ValueError(f"invalid {molecule} characters: {sorted(invalid)}")
    return sequence


def validate_record(record, require_pair=False):
    required = ["schema_version", "pair_id", "source_release", "source_record_id",
                "source_url", "evidence_type", "pairing_evidence", "protein_scope",
                "full_length_known", "rna_scope", "alternative_partner_status",
                "provenance"]
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(f"missing required fields: {missing}")
    if record["evidence_type"] not in {"genomic_association", "measured_activity", "measured_binding", "candidate_locus"}:
        raise ValueError("unknown evidence_type")
    for sequence_field, kind in [("rt_sequence", "protein"), ("rna_sequence", "rna")]:
        sequence = record.get(sequence_field)
        if require_pair and not sequence:
            raise ValueError("paired training record requires both sequences")
        if sequence != normalize_sequence(sequence, kind):
            raise ValueError(f"{sequence_field} is not normalized")
        hash_field = "rt_sha256" if kind == "protein" else "rna_sha256"
        if record.get(hash_field) != sequence_hash(sequence):
            raise ValueError(f"incorrect {hash_field}")
    if record["evidence_type"] == "genomic_association":
        if record.get("measurement") is not None or record.get("assay_endpoint") is not None:
            raise ValueError("genomic association cannot contain an assay measurement")
        if record["alternative_partner_status"] != "unmeasured":
            raise ValueError("natural association cannot label alternative partners")
    if record.get("full_length_known") and record.get("protein_scope") != "accession_full_protein":
        raise ValueError("full-length flag requires accession-level full protein evidence")
    measurement = record.get("measurement")
    if measurement is not None:
        for key in ["value", "sd", "published_score", "published_scoreINT"]:
            value = measurement.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"measurement {key} must be finite numeric")
        if measurement.get("sd") is not None and measurement["sd"] < 0:
            raise ValueError("measurement sd must be nonnegative")
        if measurement.get("n") is not None and (type(measurement["n"]) is not int or measurement["n"] < 1):
            raise ValueError("measurement n must be a positive integer")
    return record


def read_jsonl(path):
    with Path(path).open() as handle:
        for number, line in enumerate(handle, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{number}: invalid JSON") from error


def write_jsonl(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from retro_gan.data.importers import census_records, read_fasta, retdnn_records
from retro_gan.data.pipeline import fetch_source
from retro_gan.data.schema import normalize_sequence, validate_record


class DataContractTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def make_census(self):
        path = self.root / "census.csv"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["_id", "accesion", "ncRNA", "rt/clade", "msr/msd familiy", "retron (sub)"])
            writer.writeheader()
            writer.writerows([
                {"_id": "one", "accesion": "fig|1.peg.1", "ncRNA": "acgt", "rt/clade": "A", "msr/msd familiy": "RNA-A", "retron (sub)": "I"},
                {"_id": "two", "accesion": "XP_1.2", "ncRNA": "ACGA", "rt/clade": "A", "msr/msd familiy": "RNA-A", "retron (sub)": "I"},
                {"_id": "three", "accesion": "XP_2.1", "ncRNA": "", "rt/clade": "B", "msr/msd familiy": "", "retron (sub)": "II"},
            ])
        reference = self.root / "refs.fasta"
        reference.write_text(">typeI|fig|1.peg.1\nACDE\n>typeI|XP_1.1\nACDF\n>typeII|XP_2.1\nACDG\n")
        full = self.root / "full.fasta"
        full.write_text(">XP_1.2 retron protein, partial\nMACDFG\n")
        return list(census_records(path, reference, full))

    def test_accession_join_keeps_version_and_patric_pipe(self):
        records = self.make_census()
        self.assertEqual(records[0]["rt_sequence"], "ACDE")
        self.assertEqual(records[0]["rna_sequence"], "ACGU")
        self.assertEqual(records[1]["rt_sequence"], "MACDFG")
        self.assertIsNone(records[1]["reference_region_matches_full"])
        self.assertFalse(records[1]["full_length_known"])
        self.assertEqual(records[1]["protein_scope"], "accession_partial_protein")

    def test_absent_rna_is_not_a_pair_or_negative(self):
        record = self.make_census()[2]
        self.assertIsNone(record["rna_sequence"])
        self.assertEqual(record["alternative_partner_status"], "unmeasured")
        with self.assertRaisesRegex(ValueError, "requires both"):
            validate_record(record, require_pair=True)

    def test_association_cannot_gain_assay_or_negative_label(self):
        record = self.make_census()[0]
        record["measurement"] = {"value": 1}
        with self.assertRaisesRegex(ValueError, "cannot contain"):
            validate_record(record)

        record["measurement"] = None
        record["alternative_partner_status"] = "incompatible"
        with self.assertRaisesRegex(ValueError, "cannot label"):
            validate_record(record)

    def test_conflicting_recovered_reference_region_is_rejected(self):
        self.make_census()
        (self.root / "full.fasta").write_text(">fig|1.peg.1 protein\nMMMMMMMM\n")
        with self.assertRaisesRegex(ValueError, "conflicts with reference"):
            list(census_records(self.root / "census.csv", self.root / "refs.fasta", self.root / "full.fasta"))

    def test_invalid_evidence_and_nonfinite_measurements_are_rejected(self):
        record = self.make_census()[0]
        record["evidence_type"] = "assumed_binding"
        with self.assertRaisesRegex(ValueError, "unknown evidence"):
            validate_record(record)
        record["evidence_type"] = "measured_activity"
        for measurement in [{"value": float("nan")}, {"sd": float("inf")}, {"sd": -1}, {"n": 0}]:
            record["measurement"] = measurement
            with self.assertRaises(ValueError):
                validate_record(record)

    def test_fasta_invalid_duplicate_and_hash_corruption_rejected(self):
        path = self.root / "bad.fasta"
        path.write_text(">same\nACDE\n>same description\nACDF\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            list(read_fasta(path))
        with self.assertRaises(ValueError):
            normalize_sequence("ACG1", "rna")
        record = self.make_census()[0]
        record["rt_sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "incorrect"):
            validate_record(record)

    def test_corrupted_download_cache_is_not_silently_replaced(self):
        path = self.root / "source"
        path.write_text("wrong bytes")
        source = {"name": "source", "url": "https://example.invalid/source", "sha256": hashlib.sha256(b"right bytes").hexdigest()}
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            fetch_source(source, path, offline=True)
        self.assertEqual(path.read_text(), "wrong bytes")

    def test_retdnn_keeps_activity_and_published_split_separate(self):
        path = self.root / "activity.csv"
        score_name = "Score (enrichment/depletion relative to mean wt, wt=100)"
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["", "ncRNA", score_name, "SD", "N", "score", "scoreINT"])
            writer.writeheader()
            writer.writerow({"": "variant1", "ncRNA": "ACTG", score_name: "12.5", "SD": "1.2", "N": "3", "score": "-1.0", "scoreINT": "-2.0"})
        record = list(retdnn_records(path, "test"))[0]
        self.assertIsNone(record["rt_sequence"])
        self.assertEqual(record["measurement"]["value"], 12.5)
        self.assertEqual(record["published_partition"], "test")
        self.assertIsNone(record["split"])
        self.assertEqual(record["evidence_type"], "measured_activity")


if __name__ == "__main__":
    unittest.main()

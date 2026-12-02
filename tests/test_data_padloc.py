import json
from pathlib import Path
import tempfile
import unittest

from retro_gan.data.padloc import RESULT_IDS, main, published_pairs, reverse_complement, sequence_from_fasta


class PadlocPairTests(unittest.TestCase):
    def rows(self):
        shared = {"system": "retron_II-A", "seqid": "NZ_TEST.1", "system.number": "1", "strand": "+", "domain.iE.value": "1e-20"}
        return [
            {**shared, "protein.name": "RT_II-A", "target.name": "WP_1.1", "start": "300", "end": "1200"},
            {**shared, "protein.name": "msr-msd", "target.name": "NA", "start": "100", "end": "260"},
        ]

    def test_single_cognate_annotation_requires_same_system_and_strand(self):
        rows = self.rows()
        self.assertEqual(len(published_pairs(rows)[0]), 1)
        rows[1]["strand"] = "-"
        self.assertEqual(len(published_pairs(rows)[0]), 0)
        rows[1]["strand"] = "+"
        rows[1]["system.number"] = "2"
        self.assertEqual(len(published_pairs(rows)[0]), 0)

    def test_multiple_RTs_or_RNAs_and_nonsignificant_hits_rejected(self):
        rows = self.rows()
        self.assertFalse(published_pairs(rows + [rows[0]])[0])
        self.assertFalse(published_pairs(rows + [rows[1]])[0])
        rows[1]["domain.iE.value"] = "0.02"
        self.assertFalse(published_pairs(rows)[0])
        rows[1]["domain.iE.value"] = "nan"
        self.assertFalse(published_pairs(rows)[0])

    def test_IUPAC_reverse_complement_and_single_fasta(self):
        self.assertEqual(reverse_complement("ACGTRYSWKMBDHVN"), "NBDHVKMWSRYACGT")
        self.assertEqual(sequence_from_fasta(b">seq\nACGT\n"), ("seq", "ACGT"))
        with self.assertRaises(ValueError):
            sequence_from_fasta(b">one\nAC\n>two\nGT\n")

    def test_missing_or_corrupt_cache_preserves_verified_outputs(self):
        scratch = Path(__file__).resolve().parents[1] / "data" / "test-scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory(dir=scratch) as directory:
                output = Path(directory)
                original = {
                    "pairs.jsonl": "verified pairs\n",
                    "summary.json": '{"n_pairs": 12}\n',
                    "source_manifest.json": json.dumps({"files": []}) + "\n",
                }
                for filename, content in original.items():
                    (output / filename).write_text(content)
                if corrupt:
                    (output / "raw").mkdir()
                    (output / "raw" / (RESULT_IDS[0] + ".html")).write_text("corrupt cache")
                with self.assertRaisesRegex(RuntimeError, "existing outputs preserved"):
                    main(["--output", str(output), "--limit-pages", "1", "--offline"])
                for filename, content in original.items():
                    self.assertEqual((output / filename).read_text(), content)


if __name__ == "__main__":
    unittest.main()

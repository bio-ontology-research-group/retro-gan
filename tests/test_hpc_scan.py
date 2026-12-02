"""Meaningful boundaries of the candidate screen; no genome data required."""
import importlib.util
from pathlib import Path
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/hpc/scan_retron_rt.py'
spec = importlib.util.spec_from_file_location('scan_retron_rt', SCRIPT)
scan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scan)


class ThresholdTests(unittest.TestCase):
    def test_exact_inclusive_thresholds(self):
        self.assertEqual(scan.tier(160, 1e-10), 'spire_score_candidate')
        self.assertEqual(scan.tier(159.999, 1e-10), 'significant_below_score_cutoff')
        self.assertEqual(scan.tier(200, 1.001e-10), 'not_reported')

    def test_score_does_not_override_evalue(self):
        self.assertEqual(scan.tier(500, 0.1), 'not_reported')

    def test_below_threshold_is_not_a_negative_label(self):
        self.assertEqual(scan.tier(114.5, 1e-20), 'significant_below_score_cutoff')


if __name__ == '__main__':
    unittest.main()

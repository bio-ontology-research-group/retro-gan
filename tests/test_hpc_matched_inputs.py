"""Input-reuse gates must reject length mismatches and placeholder leakage."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / 'scripts/hpc/prepare_matched_joint_inputs.py'
spec = importlib.util.spec_from_file_location('matched_input_prep', MODULE)
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


class InputReuseGateTests(unittest.TestCase):
    def setUp(self):
        self.task = {'model': 'rfd4', 'prepared': 'prepared', 'receipt': 'receipt.json',
                     'lengths': {'protein': 585, 'rna': 129}}
        self.receipt = {'status': 'passed', 'expected_polymers': {'protein': 585, 'rna': 129},
                        'input_sha256': 'checked', 'full_noise_required_at_inference': True,
                        'invariance_audit': {'encoder_invariance': {
                            name: {'exactly_equal': True, 'max_absolute_difference': 0}
                            for name in ('conditioning', 'sequence_representation', 'pair_representation')}}}

    def validate(self, receipt):
        with patch.object(Path, 'read_text', return_value=json.dumps(receipt)), \
             patch.object(prep, 'sha', return_value='checked'):
            return prep.validate_receipt(self.task)

    def test_exact_input_can_be_reused(self):
        self.assertEqual(self.validate(self.receipt)['status'], 'passed')

    def test_other_length_cannot_be_reused(self):
        wrong = copy.deepcopy(self.receipt)
        wrong['expected_polymers']['protein'] = 80
        with self.assertRaisesRegex(ValueError, 'lengths'):
            self.validate(wrong)

    def test_encoder_leak_or_missing_audit_cannot_pass(self):
        for change in ('leak', 'missing'):
            with self.subTest(change=change):
                wrong = copy.deepcopy(self.receipt)
                audits = wrong['invariance_audit']['encoder_invariance']
                if change == 'leak':
                    audits['conditioning']['max_absolute_difference'] = 0.01
                else:
                    del audits['conditioning']
                with self.assertRaises(ValueError):
                    self.validate(wrong)

    def test_input_hash_mismatch_cannot_pass(self):
        wrong = copy.deepcopy(self.receipt)
        wrong['input_sha256'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.validate(wrong)


if __name__ == '__main__':
    unittest.main()

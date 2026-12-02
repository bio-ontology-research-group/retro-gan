import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('rf3_positive', ROOT / 'scripts/run_rf3_positive_control.py')
control = importlib.util.module_from_spec(spec)
spec.loader.exec_module(control)


class PositiveControlTests(unittest.TestCase):
    def test_rebase_preserves_official_chemistry_and_original(self):
        original = [{'name': control.NAME, 'components': [
            {'seq': 'AL(PBF)G', 'chain_id': chain, 'msa_path': control.MSA}
            for chain in ('A', 'B')]}]
        before = json.dumps(original, sort_keys=True)
        rebased = control.rebase_input(original, ROOT / 'outputs' / 'SOURCE')
        self.assertEqual(json.dumps(original, sort_keys=True), before)
        for old, new in zip(original[0]['components'], rebased[0]['components']):
            self.assertEqual(new['seq'], old['seq'])
            self.assertEqual(new['chain_id'], old['chain_id'])
            self.assertTrue(Path(new['msa_path']).is_absolute())
        original[0]['components'][0]['msa_path'] = 'unapproved.a3m'
        with self.assertRaises(ValueError):
            control.rebase_input(original, ROOT)

    def test_strict_official_threshold_and_missing_nonfinite_fail(self):
        for value, expected in [(0.8, False), (0.80001, True), (0.2, False),
                                (None, False), (float('nan'), False), (True, False)]:
            with self.subTest(value=value):
                self.assertEqual(control.outcome({'ptm': value})['passed'], expected)
        self.assertFalse(control.outcome({})['passed'])


if __name__ == '__main__':
    unittest.main()

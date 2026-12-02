"""A scheduler interruption must not permit a second scientific attempt."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('boltz_chunk', ROOT / 'scripts/hpc/run_boltz_scheduled_chunk.py')
chunk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chunk)


class DurableAttemptTests(unittest.TestCase):
    def setUp(self):
        directory = ROOT / 'work' / 'test-boltz-chunks'
        directory.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=directory)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def test_start_marker_survives_and_refuses_retry(self):
        identity = {'case_id': 'fixed_case', 'plan_sha256': 'fixed'}
        self.assertTrue(chunk.claim(self.folder, identity))
        # Simulate interruption before the worker starts; no execution.json exists.
        marker = self.folder / 'failed_process.json'
        saved = marker.read_bytes()
        self.assertEqual(json.loads(saved)['case_id'], 'fixed_case')
        self.assertFalse(chunk.claim(self.folder, identity))
        self.assertEqual(marker.read_bytes(), saved)

    def test_existing_execution_is_never_replaced(self):
        execution = self.folder / 'execution.json'
        execution.write_text('{"status":"completed"}')
        self.assertFalse(chunk.claim(self.folder, {'case_id': 'fixed_case'}))
        self.assertFalse((self.folder / 'failed_process.json').exists())
        self.assertEqual(execution.read_text(), '{"status":"completed"}')

    def test_all48_fixed_cases_once_pilot_excluded(self):
        plan = json.loads((ROOT / 'configs/hpc/boltz_full49_chunks_v1.json').read_text())
        manifest = json.loads((ROOT / plan['input_manifest']).read_text())
        actual = [case for group in plan['chunks'] for case in group]
        expected = [r['case_id'] for r in manifest['cases'] if r['case_id'] != plan['preserved_pilot']]
        self.assertEqual(actual, expected)
        self.assertEqual(len(set(actual)), 48)
        self.assertEqual([len(group) for group in plan['chunks']], [6] * 8)


if __name__ == '__main__':
    unittest.main()

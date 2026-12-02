import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
spec = importlib.util.spec_from_file_location('rf3_transfer_panel', ROOT / 'scripts/run_rf3_transfer_panel.py')
panel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(panel)


class TransferPanelTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / 'outputs' / 'test-rf3-transfer'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)

    def test_failed_and_missing_cases_retain_all_seven(self):
        (self.root / 'plan.json').write_text('{}')
        (self.root / 'attempts').mkdir()
        rows = [{'case_id': name, 'reused': False} for name in panel.CASE_IDS]
        digest = panel.helper.sha(self.root / 'plan.json')
        for name, status in [(panel.CASE_IDS[1], 'failed'), (panel.CASE_IDS[2], 'running')]:
            panel.helper.write(self.root / 'attempts' / f'{name}.prepare.json',
                               {'status': status, 'plan_sha256': digest})
        report = panel.summarize(self.root, {'cases': rows, 'interpretation': 'test'})
        self.assertEqual(report['planned_case_count'], 7)
        self.assertEqual(len(report['cases']), 7)
        self.assertEqual(report['assessed_count'], 0)
        self.assertEqual(report['status_counts'], {'not_started': 5, 'prepare_failed': 1, 'prepare_incomplete': 1})
        incomplete = report['cases'][2]
        self.assertEqual(incomplete['attempts']['prepare']['status'], 'running')
        self.assertIn('No scheduler liveness claim', incomplete['unfinished_marker_interpretation'])

    def test_failed_native_call_is_durable_and_cannot_retry(self):
        (self.root / 'plan.json').write_text('{}')
        plan = {'source': 'SOURCE', 'bundle': 'BUNDLE', 'settings': 'SETTINGS'}
        row = {'case_id': panel.CASE_IDS[1], 'input': 'INPUT'}
        with patch.object(panel.subprocess, 'run') as run:
            run.return_value.returncode = 3
            self.assertFalse(panel.attempt(self.root, plan, row, 'predict'))
            with self.assertRaises(FileExistsError):
                panel.attempt(self.root, plan, row, 'predict')
            self.assertEqual(run.call_count, 1)
        saved = panel.load(self.root / 'attempts' / f"{row['case_id']}.predict.json")
        self.assertEqual(saved['status'], 'failed')
        self.assertEqual(saved['returncode'], 3)

    def test_reused_completed_result_is_bound_to_raw_artifacts(self):
        (self.root / 'input.json').write_text('{}')
        (self.root / 'design.cif').write_text('preserved original')
        panel.helper.write(self.root / 'prepared.json',
                           {'native_input_sha256': panel.helper.sha(self.root / 'input.json')})
        panel.helper.write(self.root / 'execution.json',
                           {'status': 'completed', 'artifact_hashes': {'design.cif': panel.helper.sha(self.root / 'design.cif')}})
        (self.root / 'assessment.json').write_text('{}')
        hashes = {name: panel.helper.sha(self.root / name) for name in panel.REUSE_HASHES}
        with patch.object(panel, 'REUSE_HASHES', hashes):
            self.assertEqual(panel.verify_reused(self.root), hashes)
            (self.root / 'design.cif').write_text('substitution')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                panel.verify_reused(self.root)

    def test_all_remaining_cases_use_same_native_helper_and_observed_reference(self):
        plan = {'source': 'SOURCE', 'bundle': 'BUNDLE', 'settings': 'SETTINGS', 'panel': 'PANEL'}
        for name in panel.CASE_IDS[1:]:
            with self.subTest(case=name):
                row = {'case_id': name, 'input': name + '.yaml', 'observed_atoms': name + '.jsonl'}
                predict = panel.command(plan, row, Path('OUT'), 'predict')
                assess = panel.command(plan, row, Path('OUT'), 'assess')
                self.assertNotIn('--reference-observed-atoms', predict)
                self.assertEqual(predict[predict.index('--settings') + 1], 'SETTINGS')
                self.assertEqual(assess[assess.index('--native-case') + 1], name)
                self.assertEqual(assess[assess.index('--reference-observed-atoms') + 1], name + '.jsonl')


if __name__ == '__main__':
    unittest.main()

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('runtime_switch', ROOT/'scripts/switch_joint_runtime.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class RuntimeRollbackTests(unittest.TestCase):
    def setUp(self):
        parent = ROOT/'outputs/test-runtime-switch'
        parent.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=parent)
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_completed_job_absent_from_user_queue(self):
        with patch.object(module, 'run', return_value='56939203\n56939612') as query:
            self.assertNotIn(module.ORIGINAL, module.queued_ids())
            query.assert_called_once_with('squeue', '-u', 'hohndor', '-h', '-o', '%i')
        with patch.object(module, 'run', return_value=''):
            self.assertEqual(module.queued_ids(), set())

    def test_second_prefix_failure_restores_both_originals(self):
        undo = []
        for name in ['one', 'two']:
            (self.root/name).mkdir()
            (self.root/name/'receipt').write_text(name)
            (self.root/(name+'-new')).mkdir()
            (self.root/(name+'-link')).symlink_to(self.root/(name+'-new'))
        real_rename = Path.rename
        def injected(source, target):
            if source.name == 'two-link' and Path(target).name == 'two':
                raise OSError('injected link publication failure')
            return real_rename(source, target)
        with patch.object(Path, 'rename', injected):
            with self.assertRaises(OSError):
                for name in ['one', 'two']:
                    module.replace_preserving(self.root/name, self.root/(name+'-link'), self.root/(name+'-saved'), undo)
            module.rollback(undo)
        for name in ['one', 'two']:
            self.assertFalse((self.root/name).is_symlink())
            self.assertEqual((self.root/name/'receipt').read_text(), name)
            self.assertTrue((self.root/(name+'-link')).is_symlink())

    def test_existing_preflight_receipt_is_retained_byte_identically(self):
        old, new, saved = [self.root/x for x in ['old', 'new', 'saved']]
        old.mkdir(); new.mkdir()
        (old/'receipt.json').write_bytes(b'original\x00receipt')
        (new/'receipt.json').write_bytes(b'fallback receipt')
        module.replace_preserving(old, new, saved, [])
        self.assertEqual((saved/'receipt.json').read_bytes(), b'original\x00receipt')
        self.assertEqual((old/'receipt.json').read_bytes(), b'fallback receipt')

    def test_existing_preservation_destination_is_never_overwritten(self):
        saved = self.root/'saved'; saved.mkdir()
        staged = self.root/'staged'; staged.mkdir()
        with self.assertRaises(FileExistsError):
            module.replace_preserving(self.root/'absent', staged, saved, [])
        self.assertTrue(staged.is_dir())


if __name__ == '__main__':
    unittest.main()

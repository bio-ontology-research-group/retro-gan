import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('zero_gpu',ROOT/'scripts/smoke_rfd3_zero_mask_gpu.py')
gpu=importlib.util.module_from_spec(spec);spec.loader.exec_module(gpu)


class GPUComparisonTests(unittest.TestCase):
    def test_exact_comparison_and_failed_tensor_still_reports_coordinate_identity_errors(self):
        base=ROOT/'outputs/test-zero-gpu-comparison';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            root=Path(directory)
            a={key:'same' for key in gpu.COMPARE_KEYS};a.update(status='passed',
                initializer_calls=[{'P_LL':{'sha256':'equal'}}],resolved_inference_config={'seed':17,'out_dir':'baseline'})
            b=copy.deepcopy(a);b['resolved_inference_config']['out_dir']='optimized'
            arrays={'coordinates':np.zeros((2,3),dtype=np.float32),'residue':np.array(['ALA','A'])}
            for variant in ('baseline','motif-shortcut'):
                p=root/variant/'initializer_tensors';p.mkdir(parents=True)
                np.save(p/'P_LL.npy',np.zeros((2,2),dtype=np.float32))
                np.savez_compressed(root/variant/'raw_atoms.npz',**arrays)
            self.assertEqual(gpu.compare(a,b,root)['status'],'passed')
            b['initializer_calls'][0]['P_LL']['sha256']='different'
            np.save(root/'motif-shortcut/initializer_tensors/P_LL.npy',np.ones((2,2),dtype=np.float32)*.125)
            changed=copy.deepcopy(arrays);changed['coordinates'][0,0]=.25;changed['residue'][0]='GLY'
            np.savez_compressed(root/'motif-shortcut/raw_atoms.npz',**changed)
            with self.assertRaises(gpu.EquivalenceMismatch) as caught:gpu.compare(a,b,root)
            differences=caught.exception.diagnostics
            self.assertEqual(differences['initializer_tensors']['P_LL']['max_absolute_difference'],.125)
            self.assertEqual(differences['coordinate_max_absolute_difference'],.25)
            self.assertGreater(differences['coordinate_RMS_difference'],0)
            self.assertEqual(differences['identity_differing_values']['residue'],1)
            self.assertIn('initializer_calls',differences['mismatched_receipt_fields'])


if __name__=='__main__':unittest.main()

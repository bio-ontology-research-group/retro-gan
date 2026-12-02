import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('motif_capacity',ROOT/'scripts/run_rfd3_motif_zero_capacity.py')
capacity=importlib.util.module_from_spec(spec);spec.loader.exec_module(capacity)


class CapacityPrerequisiteTests(unittest.TestCase):
    def fixture(self,root):
        source={'fixture':'unit-test-only'};checkpoint={'fixture':'not-real-weights'}
        cfg={'inputs':'small80aa40nt','out_dir':'native','seed':17,'ckpt_path':'fixture',
             'low_memory_mode':False,'inference_sampler':{'num_timesteps':200}}
        expected={'config':capacity.normalized_config(cfg)}
        proof={'status':'passed','seed':17,'steps_per_fresh_engine':200,'coordinate_max_absolute_difference':0,
               'native_receipt_sha256':{},'runs':{}}
        for key in ('all_initializer_tensor_bytes_exactly_equal','full_native_atom_coordinates_exactly_equal',
                    'all_native_residue_atom_and_chain_identities_equal','all_RNG_states_equal','weights_unchanged'):proof[key]=True
        paths={}
        for variant in ('baseline','motif-shortcut'):
            p=root/variant/'receipt.json';p.parent.mkdir()
            receipt={'status':'passed','implementation_sha256':capacity.EQUIVALENCE_RUNNER_SHA,'helper_sha256':capacity.HELPER_SHA,
                     'source':source,'checkpoint':checkpoint,'seed':17,'steps':200,'samples':1,'low_memory_mode':False,
                     'fabric_precision_value':'bf16-mixed','torch_version':'2.11.0+cu128','weights_unchanged':True,'instance_forward_restored':True,
                     'model_forward_calls':1,'initializer_calls':[{'fixture':'unit test'}],
                     'dense_downstream_calls':{'process_pll':1,'project_pll':1},'resolved_inference_config':cfg}
            if variant=='motif-shortcut':receipt['shortcut']={'fast_calls':1,'fallback_calls':0}
            p.write_text(json.dumps(receipt));paths[variant]=p
            proof['native_receipt_sha256'][variant]=capacity.file_sha(p);proof['runs'][variant]={'returncode':0}
        path=root/'comparison.json';path.write_text(json.dumps(proof))
        return path,proof,paths,source,checkpoint,expected

    def test_missing_failed_tampered_or_different_helper_proof_rejected(self):
        base=ROOT/'outputs/test-capacity-prerequisites';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            path,proof,paths,source,checkpoint,runtime=self.fixture(Path(directory))
            digest=capacity.file_sha(path)
            accepted=capacity.require_equivalence(path,digest,source,checkpoint,runtime)
            self.assertEqual(accepted['comparison_sha256'],digest)
            for missing in (None,'pending','0'*64):
                with self.subTest(hash=missing),self.assertRaises(ValueError):
                    capacity.require_equivalence(path,missing,source,checkpoint,runtime)
            for field,value in [('status','failed'),('all_RNG_states_equal',False),('coordinate_max_absolute_difference',1e-9)]:
                changed=copy.deepcopy(proof);changed[field]=value;path.write_text(json.dumps(changed))
                with self.subTest(field=field),self.assertRaises(ValueError):
                    capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)
            path.write_text(json.dumps(proof))
            for field,value in [('helper_sha256','unreviewed'),('steps',100),('low_memory_mode',True),
                                ('torch_version',''),('torch_version','different-runtime'),
                                ('dense_downstream_calls',{'process_pll':0,'project_pll':0})]:
                original=json.loads(paths['motif-shortcut'].read_text());changed={**original,field:value}
                paths['motif-shortcut'].write_text(json.dumps(changed))
                modified=copy.deepcopy(proof);modified['native_receipt_sha256']['motif-shortcut']=capacity.file_sha(paths['motif-shortcut'])
                path.write_text(json.dumps(modified))
                with self.subTest(native_field=field),self.assertRaises(ValueError):
                    capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)
                paths['motif-shortcut'].write_text(json.dumps(original))

    def test_failed_prerequisite_cannot_reserve_or_start_a_draw(self):
        with patch.object(capacity,'prepare_gates',side_effect=ValueError('missing successful proof')), \
             patch.object(capacity,'fresh') as output,patch.object(Path,'open') as reservation:
            with self.assertRaisesRegex(ValueError,'missing successful proof'):
                capacity.run(SimpleNamespace())
            output.assert_not_called();reservation.assert_not_called()


if __name__=='__main__':unittest.main()

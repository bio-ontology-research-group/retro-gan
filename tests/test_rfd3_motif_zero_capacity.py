import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('motif_capacity',ROOT/'scripts/run_rfd3_motif_zero_capacity.py')
capacity=importlib.util.module_from_spec(spec);spec.loader.exec_module(capacity)


class CapacityPrerequisiteTests(unittest.TestCase):
    def fixture(self,root):
        protocol=json.loads((ROOT/'configs/joint_codesign/rfd3_initializer_boundary_v2.json').read_text())
        source={'commit':protocol['source_revision']};checkpoint={'sha256':protocol['checkpoint_sha256']}
        cfg={'inputs':'small80aa40nt','out_dir':'native','seed':17,'ckpt_path':'fixture',
             'low_memory_mode':False,'inference_sampler':{'num_timesteps':200}}
        expected={'config':capacity.normalized_config(cfg)}
        tensor={'kind':'tensor','finite':True,'dtype':'torch.bfloat16','shape':[2,3],'stride':[3,1],'sha256':'a'*64}
        output={'kind':'dict','items':[[name,copy.deepcopy(tensor)] for name in ('Q_L_init','C_L','P_LL','S_I','Z_II')]}
        before={'kind':'dict','items':[['ref_atom_name_chars',{'kind':'tensor','dtype':'torch.bfloat16','shape':[2040,4,64],'stride':[256,64,1],'sha256':'c'*64,'device':'cuda:0','storage_offset':0}],['other',{'sha256':'unchanged'}]]}
        after=copy.deepcopy(before);after['items'][0][1].update(shape=[2040,256],stride=[256,1])
        proof={'status':'passed','protocol':'initializer-boundary-v2','seed':17,'configured_steps':200,
               'executed_denoiser_calls':0,'samples_generated':0,'low_memory_mode':False,
               'all_initializer_outputs_exact':True,'original_repeat_exact':True,'boundary_stop_observed':True,
               'independent_feature_copies':True,'original_source_input_unchanged':True,'post_input_states_exact':True,
               'permitted_native_input_change':protocol['permitted_native_input_change'],'original_native_input':copy.deepcopy(before),
               'initializer_override_restored':True,'motif_override_restored':True,
               'implementation_sha256':capacity.EQUIVALENCE_RUNNER_SHA,'helper_sha256':capacity.HELPER_SHA,
               'protocol_sha256':capacity.BOUNDARY_PROTOCOL_SHA,'protocol_content':protocol,
               'torch_version':capacity.PROOF_TORCH,'fabric_precision':'bf16-mixed','source':source,'source_after':source,
               'checkpoint':checkpoint,'resolved_inference_config':cfg,'branches':[],
               'all_false_motif_feature_keys':['is_motif_atom_with_fixed_seq','is_motif_atom_with_fixed_coord']}
        for variant in ('original_a','original_b','shortcut'):
            proof['branches'].append({'variant':variant,'status':'completed',
                'input_before':copy.deepcopy(before),'input_after':copy.deepcopy(after),'output':copy.deepcopy(output),
                'source_input_before':copy.deepcopy(before),'source_input_after':copy.deepcopy(before),'tensor_storage_disjoint':True,
                'rng_before':{'cpu':'a','cuda':['b']},'rng_after':{'cpu':'a','cuda':['b']},
                'model_before':'b'*64,'model_after':'b'*64,'dense_calls':{'process_pll':1,'project_pll':1},
                'motif_override_restored':True,'shortcut':{'fast_calls':1,'fallback_calls':0} if variant=='shortcut' else None})
        path=root/'receipt.json';path.write_text(json.dumps(proof))
        return path,proof,source,checkpoint,expected

    def test_success_requires_exact_identity_and_all_branches(self):
        base=ROOT/'outputs/test-capacity-prerequisites';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            path,proof,source,checkpoint,runtime=self.fixture(Path(directory))
            accepted=capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)
            self.assertEqual(accepted['criterion'],'exact_initializer_boundary_v2')
            self.assertFalse(accepted['full_sampler_bitwise_repeatability_claimed'])
            for missing in (None,'pending','0'*64):
                with self.subTest(hash=missing),self.assertRaises(ValueError):capacity.require_equivalence(path,missing,source,checkpoint,runtime)
            changes=[('status','failed'),('helper_sha256','unreviewed'),('configured_steps',100),('low_memory_mode',True),
                     ('torch_version','different-runtime'),('executed_denoiser_calls',1),('samples_generated',1),
                     ('initializer_override_restored',False),('motif_override_restored',False),('source_after',{}),
                     ('branches',proof['branches'][:2]),('independent_feature_copies',False),('original_source_input_unchanged',False),('post_input_states_exact',False),('permitted_native_input_change',{}),('original_native_input',{}),('protocol','initializer-boundary-v1')]
            for field,value in changes:
                changed=copy.deepcopy(proof);changed[field]=value;path.write_text(json.dumps(changed))
                with self.subTest(field=field),self.assertRaises(ValueError):capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)

    def test_forged_pass_flags_do_not_hide_branch_mutation(self):
        base=ROOT/'outputs/test-capacity-prerequisites';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as directory:
            path,proof,source,checkpoint,runtime=self.fixture(Path(directory))
            for branch,field,value in [(1,'output',{}),(2,'input_after',{}),(2,'rng_after',{}),
                (2,'model_after','c'*64),(2,'dense_calls',{'process_pll':0,'project_pll':1}),
                (2,'shortcut',{'fast_calls':0,'fallback_calls':1}),(0,'status','started'),(2,'source_input_after',{}),(2,'tensor_storage_disjoint',False)]:
                changed=copy.deepcopy(proof);changed['branches'][branch][field]=value;path.write_text(json.dumps(changed))
                with self.subTest(branch=branch,field=field),self.assertRaises(ValueError):capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)
            # Matching empty tensor sets must not pass merely because all three match.
            for b in proof['branches']:b['output']={'kind':'dict','items':[]}
            path.write_text(json.dumps(proof))
            with self.assertRaisesRegex(ValueError,'complete initializer'):capacity.require_equivalence(path,capacity.file_sha(path),source,checkpoint,runtime)

    def test_failed_prerequisite_cannot_reserve_or_start_a_draw(self):
        with patch.object(capacity,'prepare_gates',side_effect=ValueError('missing successful proof')), \
             patch.object(capacity,'fresh') as output,patch.object(Path,'open') as reservation:
            with self.assertRaisesRegex(ValueError,'missing successful proof'):capacity.run(SimpleNamespace())
            output.assert_not_called();reservation.assert_not_called()


if __name__=='__main__':unittest.main()

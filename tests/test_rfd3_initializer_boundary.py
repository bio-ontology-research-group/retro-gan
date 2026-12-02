"""Fail-closed contract tests; no model or GPU needed."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from smoke_rfd3_initializer_boundary import assert_equivalent, BoundaryComplete, validate_protocol, bind_verified_identity, assert_native_poststate, independent_features, assert_independent_storage, tree_record


def branches():
    tensor={'kind':'tensor','dtype':'torch.bfloat16','shape':[2040,4,64],'stride':[256,64,1],'sha256':'exact','device':'cuda:0','storage_offset':0}
    before={'kind':'dict','items':[['ref_atom_name_chars',tensor],['other',{'sha256':'unchanged'}]]}
    after=copy.deepcopy(before);after['items'][0][1].update(shape=[2040,256],stride=[256,1])
    base={'input_before':before,'input_after':after,'source_input_before':copy.deepcopy(before),'source_input_after':copy.deepcopy(before),'tensor_storage_disjoint':True,
          'output':{'dtype':'torch.bfloat16','shape':[2,3],'stride':[3,1],'sha256':'exact'},
          'rng_before':{'cpu':'a','cuda':['b']},'rng_after':{'cpu':'a','cuda':['b']},
          'model_before':'weights','model_after':'weights',
          'dense_calls':{'process_pll':1,'project_pll':1},'motif_override_restored':True,'shortcut':None}
    result=[]
    for name in ('original_a','original_b','shortcut'):
        row=copy.deepcopy(base);row['variant']=name
        if name=='shortcut':row['shortcut']={'fast_calls':1,'fallback_calls':0}
        result.append(row)
    return result


class BoundaryContractTests(unittest.TestCase):
    def test_exact_original_repeat_and_shortcut_pass(self):
        assert_equivalent(branches())

    def test_detects_original_repeat_and_layout_mismatch(self):
        for branch,key,value in [(1,'sha256','different'),(2,'stride',[1,2]),(2,'dtype','torch.float32'),(2,'shape',[3,2])]:
            with self.subTest(branch=branch,key=key):
                rows=branches();rows[branch]['output'][key]=value
                with self.assertRaisesRegex(ValueError,'Exact branch mismatch'):assert_equivalent(rows)

    def test_rejects_state_changes_and_missing_learned_correction(self):
        for key,value in [('input_after',{}),('rng_after',{}),('model_after','changed'),
                          ('dense_calls',{'process_pll':0,'project_pll':1}),('motif_override_restored',False),('tensor_storage_disjoint',False),('source_input_after',{})]:
            with self.subTest(key=key):
                rows=branches();rows[2][key]=value
                with self.assertRaises(ValueError):assert_equivalent(rows)

    def test_rejects_fallback_missing_branch_and_wrong_order(self):
        rows=branches();rows[2]['shortcut']={'fast_calls':0,'fallback_calls':1}
        for value in (rows,branches()[:2],list(reversed(branches()))):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):assert_equivalent(value)

    def test_stop_bypasses_ordinary_native_error_handlers(self):
        self.assertTrue(issubclass(BoundaryComplete,BaseException))
        self.assertFalse(issubclass(BoundaryComplete,Exception))

    def test_protocol_rejects_changed_scope_and_helper(self):
        import json
        protocol=json.loads((SCRIPTS.parent/'configs/joint_codesign/rfd3_initializer_boundary_v2.json').read_text())
        validate_protocol(protocol,protocol['helper_sha256'])
        for key,value in [('configured_steps',100),('samples_generated',1),('low_memory_mode',True),('helper_sha256','other')]:
            with self.subTest(key=key):
                altered=copy.deepcopy(protocol);altered[key]=value
                with self.assertRaisesRegex(ValueError,'protocol mismatch'):
                    validate_protocol(altered,protocol['helper_sha256'])

    def test_actual_release_identity_must_match_protocol(self):
        protocol={'source_revision':'source','checkpoint_sha256':'weight'}
        bind_verified_identity(protocol,{'commit':'source'},{'sha256':'weight'})
        for source,checkpoint in [({'commit':'other'},{'sha256':'weight'}),({'commit':'source'},{'sha256':'other'})]:
            with self.subTest(source=source,checkpoint=checkpoint):
                with self.assertRaises(ValueError):bind_verified_identity(protocol,source,checkpoint)


    def test_only_documented_native_reshape_is_permitted(self):
        b=branches()[0]
        assert_native_poststate(b['input_before'],b['input_after'])
        for key,value in [('sha256','changed'),('dtype','torch.float32'),('device','cpu'),('storage_offset',1),('stride',[1,2040])]:
            with self.subTest(key=key):
                after=copy.deepcopy(b['input_after']);after['items'][0][1][key]=value
                with self.assertRaises(ValueError):assert_native_poststate(b['input_before'],after)
        after=copy.deepcopy(b['input_after']);after['items'][1][1]['sha256']='changed'
        with self.assertRaises(ValueError):assert_native_poststate(b['input_before'],after)

    def test_native_tensor_tree_deep_copy_preserves_layout_and_isolation(self):
        try: import torch
        except ImportError: self.skipTest('Torch not in base test environment; run with existing cached Torch for this test')
        # Offset and noncontiguous views catch clones that silently change layout.
        source={'name':torch.arange(48,dtype=torch.bfloat16).reshape(4,12)[:,2:10:2],
                'nested':[{'mask':torch.tensor([False,False])}]}
        original=tree_record(source)
        first=independent_features(source);second=independent_features(source)
        assert_independent_storage(source,first);assert_independent_storage(source,second)
        assert_independent_storage(first,second)
        self.assertEqual(tree_record(first),original);self.assertEqual(tree_record(second),original)
        first['name'][0,0]=100;first['nested'][0]['mask'][0]=True
        self.assertEqual(tree_record(source),original);self.assertEqual(tree_record(second),original)
        with self.assertRaises(ValueError):assert_independent_storage(source,dict(source))

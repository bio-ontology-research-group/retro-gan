"""Fail-closed contract tests; no model or GPU needed."""
import copy
import importlib.util
from pathlib import Path
import sys
import unittest

SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
sys.path.insert(0,str(SCRIPTS))
from smoke_rfd3_initializer_boundary import assert_equivalent, BoundaryComplete, validate_protocol, bind_verified_identity


def branches():
    base={'input_before':{'hash':'input'},'input_after':{'hash':'input'},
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
                          ('dense_calls',{'process_pll':0,'project_pll':1}),('motif_override_restored',False)]:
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
        protocol=json.loads((SCRIPTS.parent/'configs/joint_codesign/rfd3_initializer_boundary_v1.json').read_text())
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

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module);return module
chunk=load('matched_chunk',ROOT/'scripts/hpc/run_matched_rfd4_chunk.py')
dispatch=load('matched_dispatch',ROOT/'scripts/dispatch_joint_benchmark.py')


class MatchedChunkTests(unittest.TestCase):
    def setUp(self):
        proposal=chunk.read(ROOT/'configs/joint_codesign/matched_benchmark_v1.proposal.json')
        inputs=chunk.read(ROOT/'configs/hpc/matched-joint-input-preparation-v1.json')
        self.plan,self.rows=dispatch.map_inputs(proposal,inputs)
        self.pilot='length_a3466609b01fd31f:rfd4_unchanged:joint:17'
        self.policy={'backends':{'rfd4':{'python':'native-python','reused_pilot':{'attempt_id':self.pilot}}}}

    def test_exact47_remaining_draws_without_changing_full_plan(self):
        chunks=chunk.chunks_for({'attempts':self.rows},self.policy)
        flattened=sum(chunks,[])
        self.assertEqual([len(r) for r in chunks],[4]*11+[3])
        self.assertEqual(len(set(flattened)),47);self.assertNotIn(self.pilot,flattened)
        self.assertEqual(set(flattened),{r['attempt']['attempt_id'] for r in self.rows if r['backend']=='rfd4'}-{self.pilot})
        self.assertEqual((len(self.plan['attempts']),len(self.plan['monomer_attempts'])),(200,56))
        changed=copy.deepcopy(self.policy);changed['backends']['rfd4']['reused_pilot']['attempt_id']=self.pilot.replace(':17',':23')
        with self.assertRaisesRegex(ValueError,'original seed17'):chunk.chunks_for({'attempts':self.rows},changed)

    def test_failed_draw_preserved_and_never_retried(self):
        base=ROOT/'outputs/test-matched-chunk';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as name:
            root=Path(name);out=root/'logs';out.mkdir()
            d=root/'dispatch.json';d.write_text('{}');p=root/'policy.json';p.write_text('{}')
            policy={**self.policy,'output_root':str(root/'attempts')}
            row=next(r for r in self.rows if r['backend']=='rfd4' and r['attempt']['attempt_id']!=self.pilot)
            attempt_id=row['attempt']['attempt_id'];destination=Path(policy['output_root'])/row['output_key']
            def failure(*args,**kwargs):
                destination.mkdir(parents=True)
                chunk.write(destination/'dispatch_execution.json',{'attempt_id':attempt_id,'dispatch_sha256':chunk.sha(d),
                    'runtime_policy_sha256':chunk.sha(p),'status':'failed_attempt_retained'})
                chunk.write(destination/'attempt.json',{'valid':False})
                return type('Result',(),{'returncode':1})()
            with patch.object(chunk.subprocess,'run',side_effect=failure) as call:
                result=chunk.run_one(attempt_id,row,d,p,policy,Path('dispatcher'),out)
                self.assertFalse(result['valid']);self.assertEqual(result['returncode'],1)
                repeated=chunk.run_one(attempt_id,row,d,p,policy,Path('dispatcher'),out)
                self.assertEqual(call.call_count,1)
                self.assertEqual(repeated['status'],'existing_reservation_preserved_no_retry')
                self.assertFalse(repeated['valid'])
            value=chunk.read(destination/'dispatch_execution.json');value['status']='started'
            chunk.write(destination/'dispatch_execution.json',value)
            result=chunk.run_one(attempt_id,row,d,p,policy,Path('dispatcher'),out)
            self.assertEqual(result['status'],'attempt_incomplete_no_liveness_claim')
            value['runtime_policy_sha256']='changed';chunk.write(destination/'dispatch_execution.json',value)
            with self.assertRaisesRegex(ValueError,'another dispatch/policy'):
                chunk.run_one(attempt_id,row,d,p,policy,Path('dispatcher'),out)


if __name__=='__main__':unittest.main()

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('rf3_panel',Path(__file__).parents[1]/'scripts/prepare_joint_rf3_panel.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class FixedRefoldLedger(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads((Path(__file__).parents[1]/'configs/joint_codesign/matched_benchmark_v1.proposal.json').read_text())
        self.plan=m.joint_benchmark.build_plan(self.protocol)
    def test_fixed104_missing_rows_preserved_duplicate_rejected(self):
        rows=[m.joint_benchmark.empty_record(r,'missing') for r in self.plan['attempts']]
        selected=m.selected_rows(self.plan,rows);self.assertEqual(len(selected),104)
        self.assertTrue(all(m.sequence_payload(r)[0] is None for r in selected))
        for altered in (rows[:-1],rows+[rows[0]]):
            with self.assertRaisesRegex(ValueError,'missing/duplicate'):m.selected_rows(self.plan,altered)
    def test_geometry_failure_does_not_select_sequences_and_swaps_have_no_reference(self):
        r={'mode':'partner_swap','valid':False,'failure_reasons':['clashes'],'rt_sequence':'AC','rt_sha256':m.joint_benchmark.digest('AC'),'rt_length':2,'rna_sequence':'GU','rna_sha256':m.joint_benchmark.digest('GU'),'rna_length':2,'structure_path':'must_not_be_read'}
        self.assertIsNotNone(m.sequence_payload(r)[0]);self.assertIsNone(m.reference_for(r))
        r['rt_length']=3;self.assertEqual(m.sequence_payload(r)[1],['rt_length_mismatch'])
    def test_only_assessment_commands_receive_joint_reference(self):
        ref={'structure':{'path':'target.cif'},'protein_chain':'B','rna_chain':'A','protein_offset':0,'rna_offset':0}
        cmds=m.commands('worker','settings','source','bundle','input','output','name',ref)
        for phase in ('prepare','predict'):self.assertNotIn('target.cif',cmds[phase])
        self.assertIn('target.cif',cmds['assess'])
    def test_portable_parent_is_exact_and_wrong_parent_hash_rejected_by_existing_index(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            root=Path(d);pairs=[]
            for case in self.protocol['cases']:
                rt='A'*case['protein_length'];rna='U'*case['rna_length'];case.update(rt_sha256=m.joint_benchmark.digest(rt),rna_sha256=m.joint_benchmark.digest(rna))
                pairs.append({'pair_id':case['source_pair_id'],'evaluation_group':case['evaluation_group'],'rt_sequence':rt,'rna_sequence':rna,'rt_sha256':case['rt_sha256'],'rna_sha256':case['rna_sha256']})
            pairpath=root/'pairs';pairpath.write_text(''.join(json.dumps(x)+'\n' for x in pairs));self.protocol['source_pairs_sha256']=m.sha(pairpath)
            plan=m.joint_benchmark.build_plan(self.protocol);pp=root/'plan';m.write(pp,plan)
            pr=next(r for r in plan['attempts'] if r['generator']=='rfd3na_unchanged' and r['mode']=='joint' and r['seed']==17)
            cr=next(r for r in plan['attempts'] if r.get('parent_attempt_id')==pr['design_id'])
            parent=m.joint_benchmark.empty_record(pr,'');parent.update(valid=True,failure_reasons=[],planned_attempts_sha256=m.sha(pp),dispatch_receipt_path=m.HOST_ROOTS[0]+'outputs/dispatch.json')
            for prefix,letter in [('rt','A'),('rna','U')]:parent[prefix+'_sequence']=letter*parent[prefix+'_length'];parent[prefix+'_sha256']=m.joint_benchmark.digest(parent[prefix+'_sequence'])
            portable,changes=m.portable_record(parent);self.assertEqual(set(changes),{'dispatch_receipt_path'})
            self.assertEqual(m.portable_record(portable),(portable,{}))
            cascade={**portable,**cr,'parent_record_sha256':m.joint_benchmark.digest(json.dumps(portable,sort_keys=True,separators=(',',':'))),'source_all_atom_structure_sha256':None}
            rp=root/'records';rp.write_text(json.dumps(portable)+'\n'+json.dumps(cascade)+'\n')
            m.joint_benchmark.index(SimpleNamespace(planned=pp,pairs=pairpath,records=[rp],output=root/'good'))
            rp.write_text(json.dumps(parent)+'\n'+json.dumps(cascade)+'\n')
            with self.assertRaisesRegex(ValueError,'different parent record'):
                m.joint_benchmark.index(SimpleNamespace(planned=pp,pairs=pairpath,records=[rp],output=root/'bad'))
    def test_known_existing_attempt_cannot_be_redrawn_without_registry(self):
        with self.assertRaisesRegex(ValueError,'explicit reuse'):
            m.require_existing_registration(m.KNOWN_EXISTING_ID,{'sequences':[]},{},Path('outputs/nonexistent-refold-test'))
        m.require_existing_registration(m.KNOWN_EXISTING_ID,{'sequences':[]},{m.KNOWN_EXISTING_ID:{}},Path('outputs/nonexistent-refold-test'))
        with self.assertRaisesRegex(ValueError,'explicit reuse'):
            m.require_existing_registration('other',{'sequences':[]},{},Path(__file__))
        m.require_existing_registration('missing',None,{},Path(__file__))

    def test_array_reuse_binds_task_native_preparation_and_single_draw(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            root=Path(d);inp=root/'input';payload={'sequences':[]};m.write(inp,payload)
            native=root/'native.json';m.write(native,{'components':[]})
            prep=root/'prepared.json';m.write(prep,{'status':'CPU_input_gate_passed','identity':{'input_sha256':m.sha(inp),'settings_sha256':m.SETTINGS_SHA},'native_input_sha256':m.sha(native)})
            worker=root/'worker.py';worker.write_text('pinned source');settings=root/'settings';settings.write_text('pinned settings')
            with patch.object(m,'WORKER_SHA',m.sha(worker)),patch.object(m,'SETTINGS_SHA',m.sha(settings)):
                prepared=json.loads(prep.read_text());prepared['identity']['settings_sha256']=m.SETTINGS_SHA;m.write(prep,prepared)
                row={'design_id':'x','rt_sha256':'protein','rna_sha256':'rna'}
                case={'design_id':'x','ledger_row':{'design_id':'x','input':m.ref(inp),'sequence_hashes':{'rt':'protein','rna':'rna'},'commands':{'predict':[str(worker),'--output',str(root)]}},'native_gate':{'prepared':m.ref(prep),'native_input':m.ref(native)}}
                array={'source_plan_sha256':m.PLAN_SHA,'fixed_subset_count':104,'samples_per_case':1,'quality_selection_or_retry':False,'joint_reference_only_in_CPU_assessment':True,'native_worker':m.ref(worker),'settings':m.ref(settings),'cases':[case]}
                ap=root/'array';m.write(ap,array)
                launch=root/'launch';m.write(launch,{'status':'both_jobs_submitted_dependency_verified','plan_sha256':m.sha(ap),'GPU_job_id':'10','CPU_job_id':'11','new_predictions':1,'scientific_settings_unchanged':True,'retries_or_quality_selection':False})
                reuse={'launch_kind':'fixed_array','design_id':'x','input':m.ref(inp),'prepared':m.ref(prep),'launch_receipt':m.ref(launch),'array_plan':m.ref(ap),'array_task_id':0,'output':str(root),'GPU_job_id':'10','CPU_job_id':'11'}
                self.assertEqual(m.verify_reuse(reuse,row,payload),reuse)
                for key,value in [('array_task_id',1),('GPU_job_id','other'),('CPU_job_id','other')]:
                    bad=copy.deepcopy(reuse);bad[key]=value
                    with self.subTest(key=key),self.assertRaises(ValueError):m.verify_reuse(bad,row,payload)
                badrow={**row,'rt_sha256':'other'}
                with self.assertRaisesRegex(ValueError,'native case/input'):m.verify_reuse(reuse,badrow,payload)
                native.write_text('changed')
                with self.assertRaisesRegex(ValueError,'native input changed'):m.verify_reuse(reuse,row,payload)

    def test_reuse_requires_identical_sequences_and_launch_identity(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as d:
            root=Path(d);inp=root/'input';payload={'sequences':[]};m.write(inp,payload)
            prep=root/'prepared.json';m.write(prep,{'status':'CPU_input_gate_passed','identity':{'input_sha256':m.sha(inp),'settings_sha256':m.SETTINGS_SHA}})
            launch=root/'launch';m.write(launch,{'design_id':'x','prepared_sha256':m.sha(prep),'settings_sha256':m.SETTINGS_SHA,'wrapper_sha256':m.WORKER_SHA,'GPU_job_id':'1','new_RF3_samples':1,'reference_coordinates_only_during_CPU_assessment':True})
            reuse={'design_id':'x','input':m.ref(inp),'prepared':m.ref(prep),'launch_receipt':m.ref(launch),'output':str(root),'GPU_job_id':'1'}
            self.assertEqual(m.verify_reuse(reuse,{'design_id':'x'},payload),reuse)
            with self.assertRaisesRegex(ValueError,'sequences differ'):m.verify_reuse(reuse,{'design_id':'x'},{'sequences':['different']})
            changed=copy.deepcopy(reuse);changed['GPU_job_id']='2'
            with self.assertRaisesRegex(ValueError,'Reused launch'):m.verify_reuse(changed,{'design_id':'x'},payload)

if __name__=='__main__':unittest.main()

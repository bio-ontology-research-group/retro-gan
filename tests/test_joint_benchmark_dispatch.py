import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('joint_dispatch',ROOT/'scripts/dispatch_joint_benchmark.py')
dispatch=importlib.util.module_from_spec(spec);spec.loader.exec_module(dispatch)


class JointDispatchTests(unittest.TestCase):
    def test_registration_only_backend_cannot_launch_another_draw(self):
        backend={'execution_scope':'registration_only','reused_pilot':{'attempt_id':'original'}}
        dispatch.require_execution_scope(backend,'original')
        with self.assertRaisesRegex(ValueError,'production unavailable'):
            dispatch.require_execution_scope(backend,'other')
        backend['execution_scope']='production';dispatch.require_execution_scope(backend,'other')
        del backend['execution_scope']
        with self.assertRaisesRegex(ValueError,'Explicit backend'):dispatch.require_execution_scope(backend,'original')

    def setUp(self):
        self.protocol=json.loads((ROOT/'configs/joint_codesign/matched_benchmark_v1.proposal.json').read_text())
        self.inputs=json.loads((ROOT/'configs/hpc/matched-joint-input-preparation-v1.json').read_text())
        self.plan,self.rows=dispatch.map_inputs(self.protocol,self.inputs)

    def test_exact_mapping_counts_and_monomer_seeds_reject_wrong_input(self):
        self.assertEqual((len(self.rows),len({r['input_task']['id'] for r in self.rows})),(96,46))
        self.assertEqual((len(self.plan['attempts']),len(self.plan['monomer_attempts'])),(200,56))
        seeds={}
        for row in self.rows:
            a=row['attempt']
            self.assertIn(a['generator'],dispatch.ALLOWED)
            if a['mode']!='joint':
                polymer=a['mode'].removesuffix('_only')
                expected=int(dispatch.digest(a['case_id']+':'+polymer+':17')[:8],16)
                self.assertEqual(a['seed'],expected)
                seeds.setdefault((a['case_id'],polymer),set()).add(a['seed'])
        self.assertTrue(all(len(v)==1 for v in seeds.values()))
        changed=copy.deepcopy(self.inputs);changed['tasks'][0]['lengths']['rna']-=1
        with self.assertRaisesRegex(ValueError,'model/mode/polymer lengths'):
            dispatch.map_inputs(self.protocol,changed)

    def test_true_monomer_native_command_and_no_adaptation_arguments(self):
        policy={'backends':{'rfd3na':{'python':'native-python','source':'source','checkpoint':'checkpoint','checkpoint_receipt':'receipt'},
                            'rfd4':{'python':'other-python','source':'other-source','bundle':'bundle'}}}
        for row in self.rows:
            command=dispatch.command_for(row,policy,Path('plan.json'),Path('out'))
            self.assertEqual(command[command.index('--attempt-id')+1],row['attempt']['attempt_id'])
            self.assertEqual(command[command.index('--prepared')+1],row['input_task']['prepared'])
            self.assertNotIn('--selection',command);self.assertNotIn('--adapter',command)
            if row['attempt']['mode']=='rna_only':self.assertEqual(row['input_task']['lengths']['protein'],0)
            if row['attempt']['mode']=='protein_only':self.assertEqual(row['input_task']['lengths']['rna'],0)

    def test_only_registered_fullsize_original_seed_can_reuse_pilot(self):
        actual={r['attempt']['attempt_id']:r for r in self.rows}
        wanted=next(r for r in self.rows if r['backend']=='rfd4' and r['attempt']['mode']=='joint'
                    and r['attempt']['seed']==17 and r['attempt']['rt_length']==585)
        ref={'attempt_id':wanted['attempt']['attempt_id']}
        self.assertEqual(dispatch.pilot_mapping('rfd4',actual,ref),wanted)
        for changed in [r for r in self.rows if r['attempt']['mode']!='joint' or r['attempt']['seed']!=17 or r['attempt']['rt_length']!=585][:6]:
            with self.assertRaises(ValueError):dispatch.pilot_mapping('rfd4',actual,{'attempt_id':changed['attempt']['attempt_id']})
        with self.assertRaises(ValueError):dispatch.pilot_mapping('rfd3na',actual,ref)

    def test_runtime_sampling_change_not_hidden_by_path_seed_normalization(self):
        runtime={'resolved_inference_config':{'inputs':'one','out_dir':'out','ckpt_path':'ckpt','seed':17,
            'skip_existing':False,'diffusion_batch_size':1,'n_batches':1,'read_sequence_from_sequence_head':False,
            'inference_sampler':{'num_timesteps':200,'kind':'default','cfg_scale':1.5}},
            'fabric_precision_class':'MixedPrecision','fabric_precision_value':'bf16-mixed','parameter_dtypes':{'torch.float32':7}}
        original=dispatch.validate_runtime('rfd3na',runtime,self.protocol,17)
        changed=copy.deepcopy(runtime);changed['resolved_inference_config'].update(inputs='other',out_dir='otherout',seed=23)
        self.assertEqual(dispatch.validate_runtime('rfd3na',changed,self.protocol,23),original)
        changed['resolved_inference_config']['inference_sampler']['cfg_scale']=2
        self.assertNotEqual(dispatch.validate_runtime('rfd3na',changed,self.protocol,23),original)
        changed['resolved_inference_config']['inference_sampler']['num_timesteps']=100
        with self.assertRaisesRegex(ValueError,'sampling differs'):dispatch.validate_runtime('rfd3na',changed,self.protocol,23)
        with self.assertRaisesRegex(ValueError,'seed/retry'):dispatch.validate_runtime('rfd3na',runtime,self.protocol,23)

    def test_invalid_generated_output_keeps_sequences_and_planned_lengths(self):
        base=ROOT/'outputs/test-joint-dispatch';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as d:
            run=Path(d);row=self.rows[0];structure=run/'invalid.cif';structure.write_text('invalid geometry fixture')
            sequence='ACG';(run/'design_verification.json').write_text(json.dumps({'all_expected_outputs_valid':False,'designs':[{
                'file':'invalid.cif','sha256':dispatch.file_sha(structure),'issues':['backbone_incomplete'],
                'chains':[{'polymer':'rna','sequence':sequence,'sequence_sha256':dispatch.digest(sequence),'chain':'B','residue_offset':0}]}]}))
            record=dispatch.extract_record(row,run,'plan-hash')
            self.assertFalse(record['valid']);self.assertEqual(record['rna_sequence'],sequence)
            self.assertEqual(record['rna_length'],row['attempt']['rna_length'])
            self.assertIn('rna_length_mismatch',record['failure_reasons']);self.assertIn('rt_sequence_missing',record['failure_reasons'])
            self.assertEqual(len(self.rows),96)

    def test_actual_backend_import_uses_only_bound_snapshot(self):
        manifest={'attempt_runner':dispatch.reference(dispatch.RUNNER),
                  'native_implementations':{k:dispatch.reference(v) for k,v in dispatch.NATIVE_IMPLEMENTATIONS.items()}}
        backend={'python':sys.executable,'source_snapshot':str(ROOT)}
        with patch.dict('os.environ',{'PYTHONPATH':'/unreviewed/inherited/source','PYTHONNOUSERSITE':'0'}):
            env,proof=dispatch.verified_backend_environment(backend,manifest)
        self.assertEqual(env['PYTHONPATH'],str(ROOT/'src'));self.assertEqual(env['PYTHONNOUSERSITE'],'1')
        self.assertEqual(proof['PYTHONPATH'],str(ROOT/'src'))
        for name,value in proof['modules'].items():
            self.assertEqual(Path(value['path']).parent,ROOT/'src/retro_gan/models')
            self.assertEqual(value['sha256'],dispatch.file_sha(Path(value['path'])))
        with self.assertRaisesRegex(ValueError,'outside the frozen source snapshot'):
            dispatch.verified_backend_environment({**backend,'source_snapshot':str(ROOT/'other')},manifest)

    def test_rfd4_execution_must_record_audited_implementation_hash(self):
        base=ROOT/'outputs/test-joint-dispatch';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as d:
            root=Path(d);prepared=root/'prepared';prepared.mkdir();run=root/'run';run.mkdir()
            row=copy.deepcopy(next(r for r in self.rows if r['backend']=='rfd4' and r['attempt']['mode']=='joint'))
            (prepared/'input.cif').write_text('fixture')
            release={'pristine':'fixture'}
            receipt={'release':release};(prepared/'receipt.json').write_text(json.dumps(receipt))
            row['input_task']['prepared']=str(prepared);row['native_input_receipt']=dispatch.reference(prepared/'receipt.json')
            expected_hash=dispatch.file_sha(dispatch.NATIVE_IMPLEMENTATIONS['rfd4'])
            execution={'adapted':False,'exit_code':0,'seed':row['attempt']['seed'],'samples':1,'implementation_sha256':expected_hash,
                'mode':'joint','expected_polymers':dispatch.expected_lengths(row['attempt']),
                'prepared_receipt_sha256':dispatch.file_sha(prepared/'receipt.json'),'input_sha256':dispatch.file_sha(prepared/'input.cif'),'release':release}
            runtime={'resolved_inference_config':{'inputs':'fixture','out_dir':'out','hf_ckpt_path':'bundle','seed':row['attempt']['seed'],
                'skip_existing':False,'num_replicates':1,'batch_size':1,'precision':'bf16-mixed','adapter_path':None,
                'generation':{'args':{'nsteps':60,'guidance_w':1.,'partial_t_backbone':None,'partial_t_latent':None,
                                     'partial_trajectory_fraction_steps':None,'inverse_folding':False},
                              'n_recycle_schedule':[[60,3]],'val_set_name_override':'fixture'}},
                'full_simulation_calls':1,'partial_simulation_calls':0,'load_time_nn_overrides':{},'parameter_dtypes':{}}
            (run/'execution.json').write_text(json.dumps(execution));(run/'resolved_runtime.json').write_text(json.dumps(runtime))
            dispatch.verify_run(row,run,self.protocol,implementation_sha256=expected_hash)
            execution['implementation_sha256']='changed-wrapper';(run/'execution.json').write_text(json.dumps(execution))
            with self.assertRaisesRegex(ValueError,'implementation differs'):
                dispatch.verify_run(row,run,self.protocol,implementation_sha256=expected_hash)

    def test_backend_readiness_is_independent_and_common_attempts_unchanged(self):
        from retro_gan.models.joint_benchmark import build_plan,require_backend_resource,COMMON_FROZEN_STATUS
        common=json.loads((ROOT/'configs/joint_codesign/matched_benchmark_v1.common.json').read_text())
        new=build_plan(common)
        self.assertEqual(new['attempts'],self.plan['attempts']);self.assertEqual(new['monomer_attempts'],self.plan['monomer_attempts'])
        self.assertEqual(common['backend_resource_gates']['rfd3na']['status'],'passed')
        self.assertEqual(common['backend_resource_gates']['rfd3na']['resource_history'][0]['status'],
                         'pending_larger_memory_resource_pilot')
        base=ROOT/'outputs/test-joint-dispatch';base.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=base) as d:
            root=Path(d);execution=root/'execution.json';runtime=root/'runtime.json'
            implementation=dispatch.file_sha(dispatch.NATIVE_IMPLEMENTATIONS['rfd4'])
            e={'exit_code':0,'adapted':False,'seed':17,'samples':1,'expected_polymers':{'protein':585,'rna':129},
               'release':{'software_fixture':'not_a_native_resource_claim'},'implementation_sha256':implementation}
            execution.write_text(json.dumps(e));runtime.write_text(json.dumps({'full_simulation_calls':1,'partial_simulation_calls':0,
                'resolved_inference_config':{'seed':17,'num_replicates':1,'batch_size':1,'generation':{'args':{'nsteps':60}}}}))
            gate={'status':'passed','execution':dispatch.reference(execution),'runtime':dispatch.reference(runtime),
                  'project_implementation_sha256':implementation,'source_identity':e['release']}
            protocol={**self.protocol,'status':COMMON_FROZEN_STATUS,'backend_resource_gates':{
                'rfd4':gate,'rfd3na':{'status':'pending_larger_memory_resource_pilot'}}}
            self.assertEqual(require_backend_resource(protocol,'rfd4'),gate)
            with self.assertRaisesRegex(ValueError,'unavailable'):require_backend_resource(protocol,'rfd3na')
            e['exit_code']=1;execution.write_text(json.dumps(e));gate['execution']=dispatch.reference(execution)
            with self.assertRaisesRegex(ValueError,'lacks successful'):require_backend_resource(protocol,'rfd4')


if __name__=='__main__':unittest.main()

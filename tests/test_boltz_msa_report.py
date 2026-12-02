import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

SCRIPT=Path(__file__).resolve().parents[1]/'scripts/report_boltz_training_msa_panel.py'
spec=importlib.util.spec_from_file_location('msa_report',SCRIPT)
report=importlib.util.module_from_spec(spec);spec.loader.exec_module(report)


class MSAAssessmentReportTests(unittest.TestCase):
    def setUp(self):
        base=SCRIPT.parents[1]/'outputs/test-msa-report';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)

    def write(self,name,value):
        path=self.root/name;path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(value));return path

    def execution(self):
        inp=self.write('input.yaml',{'version':1})
        source={'boltz.main':report.provenance.BOLTZ_MAIN_SHA,'offline_runner':report.provenance.GENERIC_WORKER_SHA}
        prepared=self.write('prepared.json',{'input_sha256':report.sha(inp),'source_sha256':source,
            'settings_sha256':report.provenance.SETTINGS_SHA,'cache':{'checkpoint_sha256':report.provenance.CHECKPOINT_SHA}})
        structure,confidence=report.prediction_paths(self.root,inp)
        structure.parent.mkdir(parents=True);structure.write_text('structure fixture');confidence.write_text('{}')
        plddt=structure.parent/'plddt_input_model_0.npz';plddt.write_bytes(b'fixture')
        execution={'status':'completed','input_sha256':report.sha(inp),'settings_sha256':report.provenance.SETTINGS_SHA,
            'source_sha256':source,'cache':{'checkpoint_sha256':report.provenance.CHECKPOINT_SHA},'seed':17,'sample_rank':0,
            'core_model_modified':False,'prepared_receipt_sha256':report.sha(prepared),'condition':report.provenance.CONDITION_ID,
            'artifacts':{str(p.relative_to(self.root)):{'sha256':report.sha(p),'bytes':p.stat().st_size} for p in (structure,confidence,plddt)}}
        self.write('execution.json',execution)
        return inp,structure,confidence,execution

    def test_poor_quality_is_valid_observation_but_tampered_worker_or_confidence_is_not(self):
        inp,structure,confidence,execution=self.execution()
        report.verify_execution(self.root,inp,kind='msa',case_id='test')
        policy=self.write('policy.json',{})
        assessment={'status':'assessed','input_structure_sha256':report.sha(structure),
            'confidence_sha256':report.sha(confidence),'expected_input_sha256':report.sha(inp),'policy_sha256':report.sha(policy),
            'quality_gate':{'joint_quality_pass':False,'failure_reasons':['low_bidirectional_pair_iptm']}}
        self.assertFalse(report.verify_assessment(assessment,structure,confidence,inp,policy)['quality_gate']['joint_quality_pass'])
        with self.assertRaisesRegex(ValueError,'did not pass unchanged quality policy'):
            report.provenance.verify_prediction_artifacts(self.root/'execution.json',structure,confidence,
                assessment,report.sha(inp),report.sha(policy),case_id='test')
        altered=copy.deepcopy(execution);altered['source_sha256']['offline_runner']='other-worker'
        self.write('execution.json',altered)
        with self.assertRaisesRegex(ValueError,'identity/budget'):
            report.verify_execution(self.root,inp,kind='msa',case_id='test')
        self.write('execution.json',execution);confidence.write_text('{"edited":true}')
        with self.assertRaisesRegex(ValueError,'execution inventory'):
            report.verify_execution(self.root,inp,kind='msa',case_id='test')
        with self.assertRaisesRegex(ValueError,'confidence/input/policy'):
            report.verify_assessment(assessment,structure,confidence,inp,policy)

    def test_all49_denominators_keep_missing_failed_and_poor_quality_metrics(self):
        rows=[]
        for i in range(49):
            empty={'prediction_status':'missing_prediction','assessment_status':'missing','joint_quality_pass':False,
                   'metrics':dict.fromkeys(report.METRICS)}
            row={'split':'train' if i<33 else 'validation','no_msa':copy.deepcopy(empty),'msa':copy.deepcopy(empty)}
            if i in (0,33):
                for condition,value in [('no_msa',.3),('msa',.4)]:
                    row[condition].update(prediction_status='completed',assessment_status='assessed')
                    row[condition]['metrics']['protein_mean_plddt']=value
            if i==1:row['msa']['prediction_status']='worker_failed'
            rows.append(row)
        result=report.summarize_pairs(rows)
        self.assertEqual((result['train']['planned'],result['validation']['planned']),(33,16))
        for split in ('train','validation'):
            metric=result[split]['paired_msa_minus_no_msa']['protein_mean_plddt']
            self.assertEqual(metric['paired_count'],1);self.assertAlmostEqual(metric['mean_difference'],.1)
            self.assertEqual(result[split]['conditions']['msa']['qualified'],0)
            self.assertIsNone(result[split]['paired_msa_minus_no_msa']['rna_mean_plddt']['mean_difference'])
        self.assertEqual(result['train']['conditions']['msa']['prediction_status_counts']['worker_failed'],1)

    def test_stale_running_is_incomplete_not_live_and_nonfinite_metrics_rejected(self):
        self.write('execution.json',{'status':'running'})
        self.assertEqual(report.observed_status(self.root),'incomplete_prediction')
        (self.root/'execution.json').write_text('{broken')
        self.assertEqual(report.observed_status(self.root),'malformed_execution_receipt')
        assessment={'status':'assessed','quality_gate':{'residue_mean_plddt':{'A':float('nan'),'B':.2},
            'directed_pair_iptm':[.2,.3],'geometry':{'RNA_RT_distinct_residue_contacts_4p5A':2,
                'interchain_heavy_atom_pairs_below_1p5A':0,'chains':{'A':{'backbone_bond_outliers':0},'B':{'backbone_bond_outliers':0}}}}}
        with self.assertRaisesRegex(ValueError,'Nonfinite'):report.metric_values(assessment)

    def test_actual_assessor_invalid_geometry_returns_zero_with_failed_receipt(self):
        structure=self.root/'empty.pdb';structure.write_text('END\n')
        output=self.root/'invalid_assessment.json'
        completed=subprocess.run([sys.executable,'-m','retro_gan.evaluation.joint_structure',
            '--structure',str(structure),'--output',str(output)],capture_output=True,text=True)
        self.assertEqual(completed.returncode,0,completed.stderr)
        assessment=report.read(output)
        self.assertEqual(assessment['status'],'invalid_or_unassessable')
        self.assertEqual(assessment['input_structure_sha256'],report.sha(structure))
        self.assertEqual(report.metric_values(assessment),dict.fromkeys(report.METRICS))
        report.verify_assessment(assessment,structure,self.root/'unconsumed_confidence.json',
                                 self.root/'unconsumed_input.json',self.root/'unconsumed_policy.json')

    def test_calibration_case_and_draw_cannot_be_substituted(self):
        inp,_,_,execution=self.execution()
        execution.update(condition='TRAIN-only-protein-MSA-calibration; separate from frozen no-MSA v1',
                         slurm_job_id=report.provenance.CALIBRATION_JOB_ID)
        execution['source_sha256']['offline_runner']=report.provenance.CALIBRATION_WORKER_SHA
        prepared=report.read(self.root/'prepared.json');prepared['source_sha256']=execution['source_sha256']
        self.write('prepared.json',prepared);execution['prepared_receipt_sha256']=report.sha(self.root/'prepared.json')
        self.write('execution.json',execution)
        report.verify_execution(self.root,inp,kind='calibration',case_id=report.provenance.CALIBRATION_CASE_ID)
        with self.assertRaisesRegex(ValueError,'original case/draw'):
            report.verify_execution(self.root,inp,kind='calibration',case_id='foreign')
        execution['slurm_job_id']='another-draw';self.write('execution.json',execution)
        with self.assertRaisesRegex(ValueError,'original case/draw'):
            report.verify_execution(self.root,inp,kind='calibration',case_id=report.provenance.CALIBRATION_CASE_ID)


if __name__=='__main__':unittest.main()

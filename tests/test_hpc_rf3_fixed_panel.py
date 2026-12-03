import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('rf3_dispatch',Path(__file__).parents[1]/'scripts/hpc/run_rf3_fixed_panel_case.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class RF3FixedArrayIntegrity(unittest.TestCase):
    def setUp(self):
        root=Path(__file__).parents[1]/'outputs';root.mkdir(exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
    def ref(self,path):return {'path':str(path),'sha256':m.sha(path)}
    def case(self):
        out=self.root/'case';out.mkdir();inp=self.root/'sequence.json';m.write(inp,{'sequences':[]});native=out/'input.json';m.write(native,{'components':[]})
        prepared={'status':'CPU_input_gate_passed','identity':{'input_sha256':m.sha(inp),'settings_sha256':m.SETTINGS_SHA},'native_input_sha256':m.sha(native)}
        m.write(out/'prepared.json',prepared)
        case={'design_id':'case','ledger_row':{'input':self.ref(inp),'commands':{'predict':['worker','--output',str(out),'--phase','predict']},'reference':None},'native_gate':{'prepared':self.ref(out/'prepared.json'),'native_input':self.ref(native)}}
        return out,prepared,case
    def test_native_gate_tampering_and_reference_in_model_input_rejected(self):
        out,p,c=self.case();self.assertEqual(m.case_identity(c),(out,p))
        c['ledger_row']['commands']['predict']+=['--reference-structure','x']
        with self.assertRaisesRegex(ValueError,'Reference passed'):m.case_identity(c)
        c['ledger_row']['commands']['predict']=c['ledger_row']['commands']['predict'][:-2]
        p['identity']['settings_sha256']='changed';m.write(out/'prepared.json',p)
        with self.assertRaisesRegex(ValueError,'Artifact identity'):m.case_identity(c)
    def test_completed_label_cannot_hide_wrong_identity_or_artifact(self):
        out,p,c=self.case();artifact=out/'model.cif';artifact.write_text('coordinates')
        e={'status':'completed','identity':p['identity'],'prepared_sha256':c['native_gate']['prepared']['sha256'],'reference_coordinates_provided_to_model':False,'artifact_hashes':{'model.cif':m.sha(artifact)}}
        m.write(out/'execution.json',e);m.completed_execution(out,p,e['prepared_sha256'])
        e['identity']={};m.write(out/'execution.json',e)
        with self.assertRaisesRegex(ValueError,'frozen sequence-only'):m.completed_execution(out,p,e['prepared_sha256'])
        e['identity']=p['identity'];m.write(out/'execution.json',e);artifact.write_text('changed')
        with self.assertRaisesRegex(ValueError,'artifact changed'):m.completed_execution(out,p,e['prepared_sha256'])
    def test_failed_native_attempt_is_retained_and_cannot_retry(self):
        out,p,c=self.case();a=SimpleNamespace(task=0,plan_sha256='plan')
        with patch.object(m.subprocess,'run',return_value=SimpleNamespace(returncode=9)) as invoke:
            with self.assertRaisesRegex(RuntimeError,'exit 9'):m.predict(a,{'cases':[c]})
            self.assertEqual(m.load(out/'array_attempt.json')['status'],'failed')
            with self.assertRaises(FileExistsError):m.predict(a,{'cases':[c]})
            self.assertEqual(invoke.call_count,1)
    def test_assessment_preserves_all_ten_missing_predictions(self):
        out,p,c=self.case();a=SimpleNamespace(output=self.root/'assessment',plan_sha256='plan')
        cases=[{**c,'design_id':str(i)} for i in range(10)]
        m.assess(a,{'cases':cases,'array_task_count':10});report=m.load(a.output/'report.json')
        self.assertEqual(report['planned_cases'],10);self.assertEqual(len(report['cases']),10)
        self.assertEqual(report['counts'],{'prediction_missing':10})
    def test_submitted_array_count_must_match_plan(self):
        with patch.dict(m.os.environ,{'SLURM_ARRAY_TASK_COUNT':'10'}):
            with self.assertRaisesRegex(ValueError,'Slurm array count'):
                m.predict(SimpleNamespace(task=0),{'array_task_count':2,'cases':[{},{}]})

    def test_supplementary_requires_all_exact_cpu_attempts(self):
        ids = [f"planned-{number}" for number in range(45)]
        ledger = {
            "fixed_subset_count": 45, "CPU_preparation_count": 10,
            "generation_plan": {"sha256": m.SUPPLEMENTARY_PLAN_SHA},
            "worker": {"sha256": m.WORKER_SHA}, "settings": {"sha256": m.SETTINGS_SHA},
            "cases": [{"design_id": identifier,
                       "status": "ready_for_native_CPU_preparation" if number < 10 else "pending",
                       "source_kind": "observed_fragments" if number < 5 else "generated_or_derived",
                       "commands": {"prepare": ["worker", "--phase", "prepare"]}}
                      for number, identifier in enumerate(ids)],
        }
        attempts = [{"design_id": identifier, "status": "completed", "returncode": 0,
                     "command": ["python", "worker", "--phase", "prepare"],
                     "prepared": {}, "native_input": {}} for identifier in ids[:10]]
        receipt = {"status": "completed", "manifest": {"sha256": m.SUPPLEMENTARY_MANIFEST_SHA},
                   "attempts": attempts}
        cases = m.supplementary_cases(ledger, receipt)
        self.assertEqual([case["design_id"] for case in cases], ids[:10])
        self.assertTrue(all(case["ledger_row"]["commands"] ==
                            {"predict": ["worker", "--phase", "predict"]} for case in cases))
        attempts[0]["command"] += ["--reference-structure", "fragment.pdb"]
        with self.assertRaisesRegex(ValueError, "approved sequence-only command"):
            m.supplementary_cases(ledger, receipt)
        attempts.pop()
        with self.assertRaisesRegex(ValueError, "CPU preparation is incomplete"):
            m.supplementary_cases(ledger, receipt)

    def test_array_excludes_existing_queued_rfd4_and_duplicate_ids(self):
        ledger=self.root/'ledger';gate=self.root/'gate';m.write(ledger,{});m.write(gate,{})
        config=self.root/'plan';p={'array_task_count':10,'fixed_subset_count':104,'cases':[{'design_id':str(i)} for i in range(10)],'ledger':self.ref(ledger),'CPU_ready_report':self.ref(gate)}
        for bad in (m.EXCLUDED_ID,'1'):
            p['cases'][0]['design_id']=bad;m.write(config,p)
            with self.assertRaisesRegex(ValueError,'Duplicate case or already queued'):m.plan(config,m.sha(config))

if __name__=='__main__':unittest.main()

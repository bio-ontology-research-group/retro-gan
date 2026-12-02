import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('adaptation_stage',ROOT/'scripts/run_rfd4_adaptation_stage.py')
stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)


class AdaptationLaunchTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'configs/joint_codesign/rfd4_adaptation_execution_v1.pending.json').read_text())
        base=ROOT/'outputs/test-adaptation-launch';base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.baseline=self.root/'baseline.json';self.baseline.write_text('{}')
        self.config['refs']['baseline_execution']={'path':str(self.baseline),'sha256':stage.file_sha(self.baseline)}
        self.config['refs']['prepared_manifest']['sha256']='prepared-hash'

    def args(self,**kwargs):
        return SimpleNamespace(**{'phase':'train','trial':'lr1e-5','stage':'pilot','resume':None,'resume_sha256':None,
                                   'output':self.root/'out','training_receipts':None,'training_receipt_sha256':None,**kwargs})

    def test_pending_labels_and_empty_validation_never_launch(self):
        with self.assertRaisesRegex(ValueError,'requires reviewed qualified-data'):
            stage.verify_config(self.config,'prepare')
        config=copy.deepcopy(self.config);config['status']='reviewed_for_execution'
        pair={'pair_id':'p','evaluation_group':'g','split':'train'}
        objects={'pairs':json.dumps(pair)+'\n','qualified_manifest':json.dumps({'cases':[{'case_id':'one',**pair,'filter_pass':True}]}),
                 'derived_condition':json.dumps({'status':'assessment_complete','ready_for_qualification':True})}
        for key,value in objects.items():
            path=self.root/(key+'.json');path.write_text(value);config['refs'][key]={'path':str(path),'sha256':stage.file_sha(path)}
        with self.assertRaisesRegex(ValueError,'training AND validation'):
            stage.verify_config(config,'prepare')

    def test_pilot_is_first_low_lr25_updates_and_never_restart_as_complete(self):
        command=stage.command(self.config,self.args())
        self.assertIn('retro_gan.models.joint_rfd4_training',command)
        self.assertEqual(command[command.index('--max-updates')+1],'25')
        self.assertEqual(float(command[command.index('--lr')+1]),1e-5)
        self.assertNotIn('--resume',command)
        with self.assertRaisesRegex(ValueError,'First real pilot'):
            stage.command(self.config,self.args(trial='lr3e-5'))
        with self.assertRaisesRegex(ValueError,'never restart'):
            stage.command(self.config,self.args(stage='complete'))
        full=stage.command(self.config,self.args(trial='lr3e-5',stage='complete'))
        self.assertEqual(full[full.index('--max-updates')+1],'200')
        self.assertEqual(float(full[full.index('--lr')+1]),3e-5)

    def test_resume_binds_actual_state_and_same_trial_not_selected_optimizer(self):
        state=self.root/'state.pt';state.write_bytes(b'software-fixture-current-state')
        receipt={'learning_rate':1e-5,'prepared_manifest_sha256':'prepared-hash','protocol':stage.PROTOCOL,
                 'resume_supported':True,'update':25,'state_sha256':stage.file_sha(state)}
        path=self.root/'receipt.json';path.write_text(json.dumps(receipt))
        args=self.args(stage='resume',resume=path,resume_sha256=stage.file_sha(path))
        command=stage.command(self.config,args)
        self.assertEqual(command[command.index('--resume')+1],str(path))
        self.assertEqual(command[command.index('--max-updates')+1],'200')
        with self.assertRaisesRegex(ValueError,'same trial/data/protocol'):
            stage.command(self.config,self.args(stage='resume',trial='lr3e-5',resume=path,resume_sha256=stage.file_sha(path)))
        state.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'changed reviewed artifact'):
            stage.command(self.config,args)


if __name__=='__main__':unittest.main()

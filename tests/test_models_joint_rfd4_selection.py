import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from retro_gan.models.joint_diffusion import file_sha,write_json
from retro_gan.models.joint_rfd4_selection import select,verify_selected_adapter
from retro_gan.models.joint_rfd4_training import PROTOCOL,FROZEN_PAIRS_SHA,FROZEN_SPLIT_SHA,QUALITY_POLICY_SHA,SOURCE_PANEL_SHA

class AdapterSelectionGate(unittest.TestCase):
    def test_validation_winner_binding_and_adapter_tamper_rejection(self):
        scratch=Path(__file__).resolve().parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory);prepared=root/'prepared';prepared.mkdir();release={'exact_base':'test-fixture'}
            write_json(prepared/'manifest.json',{'release':release,'pairs_sha256':FROZEN_PAIRS_SHA,'split_manifest_sha256':FROZEN_SPLIT_SHA,
                'quality_policy_sha256':QUALITY_POLICY_SHA,'source_panel_sha256':SOURCE_PANEL_SHA,'cases':[{'case_id':'v','split':'validation'}]})
            reports=[]
            for i,(lr,loss) in enumerate([(1e-5,2.),(3e-5,1.)]):
                trial=root/f'trial{i}';adapter=trial/'selected_adapter';adapter.mkdir(parents=True)
                (adapter/'adapter_model.safetensors').write_bytes(f'weights{i}'.encode());write_json(adapter/'adapter_config.json',{'rank':8})
                write_json(trial/'validation_history.json',[{'update':25,'selection_loss':loss,'cases':[{'case_id':'v','noise_grid_results':[{'noise_time':t} for t in PROTOCOL['validation_time_grid']]}]}])
                write_json(trial/'training.json',{'status':'completed','capped_resource_pilot':False,'protocol':PROTOCOL,'release':release,
                    'prepared_manifest_sha256':file_sha(prepared/'manifest.json'),'learning_rate':lr,'selected_update':25,'selected_validation_loss':loss,
                    'selected_adapter_file_sha256':file_sha(adapter/'adapter_model.safetensors'),'selected_adapter_config_sha256':file_sha(adapter/'adapter_config.json'),
                    'selected_adapter_state_sha256':f'state{i}','selected_adapter_is_unchanged_baseline':False,
                    'validation_history_sha256':file_sha(trial/'validation_history.json')})
                reports.append(trial/'training.json')
            selection=root/'selection.json'
            with contextlib.redirect_stdout(io.StringIO()):select(SimpleNamespace(prepared=prepared,training_receipts=reports,output=selection))
            binding=verify_selected_adapter(selection,prepared,release)
            self.assertEqual(binding['selected_learning_rate'],3e-5)
            with self.assertRaises(ValueError):verify_selected_adapter(selection,prepared,{'exact_base':'another'})
            (root/'trial1/selected_adapter/adapter_model.safetensors').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'adapter bytes'):verify_selected_adapter(selection,prepared,release)

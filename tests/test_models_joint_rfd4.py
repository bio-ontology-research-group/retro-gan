import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch
from retro_gan.models.joint_rfd4 import placeholder_pdb, verify_release

class RFD4InputGate(unittest.TestCase):
    def test_hf_diagnostic_ignores_only_native_unused_checkpoint_paths(self):
        try:
            from omegaconf import OmegaConf
            from omegaconf.errors import InterpolationResolutionError
        except ImportError:self.skipTest('Optional native OmegaConf dependency is unavailable')
        from retro_gan.models.joint_rfd4_run import diagnostic_configs
        with patch.dict(os.environ,{},clear=True):
            cfg=OmegaConf.create({'hf_ckpt_path':'verified-local-bundle','ckpt_path':'${oc.env:DATA_PATH}/flow_checkpoints',
                'ckpt_name':'legacy.ckpt','autoencoder_ckpt_path':'${oc.env:DATA_PATH}/ae.ckpt',
                'steps':60,'effective_steps':'${steps}'})
            before=OmegaConf.to_container(cfg,resolve=False)
            with self.assertRaises(InterpolationResolutionError):OmegaConf.to_container(cfg,resolve=True)
            receipt=diagnostic_configs(cfg,OmegaConf.create({'model_width':384}))
            self.assertEqual(receipt['unresolved_inference_config'],before)
            self.assertEqual(OmegaConf.to_container(cfg,resolve=False),before)
            self.assertEqual(receipt['resolved_inference_config']['effective_steps'],60)
            self.assertEqual(set(receipt['unused_legacy_checkpoint_fields']),{'ckpt_path','ckpt_name','autoencoder_ckpt_path'})
            self.assertNotIn('DATA_PATH',os.environ)
            cfg.steps='${oc.env:MISSING_EFFECTIVE_SETTING}'
            with self.assertRaises(InterpolationResolutionError):diagnostic_configs(cfg,OmegaConf.create({}))
            cfg.steps=60;cfg.hf_ckpt_path=None
            with self.assertRaises(InterpolationResolutionError):diagnostic_configs(cfg,OmegaConf.create({}))

    def test_placeholder_has_only_requested_polymers(self):
        lines=placeholder_pdb(80,40).splitlines()
        atoms=[x for x in lines if x.startswith('ATOM')]
        residues={(x[21],int(x[22:26]),x[17:20].strip()) for x in atoms}
        self.assertEqual(len([x for x in residues if x[0]=='A' and x[2]=='ALA']),80)
        self.assertEqual(len([x for x in residues if x[0]=='B' and x[2]=='A']),40)
        self.assertEqual(len(residues),120)
        self.assertEqual({x[76:78].strip() for x in atoms},{'C','N','O','P'})
        for invalid in [0,-1,1000,True,1.5]:
            with self.subTest(invalid=invalid),self.assertRaises(ValueError):placeholder_pdb(invalid,40)

    def test_release_checks_exact_checkpoint_and_source(self):
        with patch('retro_gan.models.joint_rfd4.subprocess.check_output',return_value='wrong'):
            with self.assertRaisesRegex(ValueError,'source commit'):verify_release(Path('.'),Path('.'))

    def test_supplied_native_model_consumes_only_reviewed_load_time_override(self):
        from retro_gan.models.joint_rfd4_run import consume_loaded_model_overrides
        cfg={'nn':{'attention_type':'torch','tri_mult_backend':None}}
        self.assertEqual(consume_loaded_model_overrides(cfg),{'attention_type':'torch'})
        self.assertTrue(all(v is None for v in cfg['nn'].values()))
        with self.assertRaises(ValueError):consume_loaded_model_overrides({'nn':{'attention_type':'torch','tri_mult_backend':'changed'}})

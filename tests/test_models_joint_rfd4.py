import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from retro_gan.models.joint_rfd4 import placeholder_pdb, verify_release

class RFD4InputGate(unittest.TestCase):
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

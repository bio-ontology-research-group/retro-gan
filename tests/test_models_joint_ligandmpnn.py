import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from retro_gan.models.joint_ligandmpnn import scaffold_atoms,verify_scaffold,write_exact_pdb,validate_parent_identity,RFD3_WEIGHT_SHA,run,validate_main_plan
from retro_gan.models.joint_benchmark import digest,build_plan,COMMON_FROZEN_STATUS
from retro_gan.models.joint_diffusion import file_sha,FOUNDRY_COMMIT,CHECKPOINT_URL,CHECKPOINT_BYTES,PARSER_FIXTURE_SHA


def atom(residue,name,xyz):
    return {'residue':residue,'atom':name,'xyz':xyz,'element':name[0],'occupancy':1.,'bfactor':0.}


class LigandMPNNScaffoldContract(unittest.TestCase):
    def test_current_common_plan_requires_successful_RFD3_resource_gate(self):
        root=Path(__file__).resolve().parents[1];scratch=root/'outputs/test-cascade-common';scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            temp=Path(directory);execution=temp/'execution.json';runtime=temp/'runtime.json'
            protocol=json.loads((root/'configs/joint_codesign/matched_benchmark_v1.proposal.json').read_text())
            protocol['status']=COMMON_FROZEN_STATUS
            source={'commit':FOUNDRY_COMMIT}
            e={'exit_code':0,'adapted':False,'seed':17,'samples':1,'case':{'expected_polymers':{'protein':585,'rna':129}},
               'source':source,'checkpoint':{'sha256':RFD3_WEIGHT_SHA}}
            execution.write_text(json.dumps(e))
            runtime.write_text(json.dumps({'resolved_inference_config':{'seed':17,'diffusion_batch_size':1,'n_batches':1,
                'read_sequence_from_sequence_head':False,'inference_sampler':{'num_timesteps':200}}}))
            gate={'status':'passed','execution':{'path':str(execution),'sha256':file_sha(execution)},
                  'runtime':{'path':str(runtime),'sha256':file_sha(runtime)},
                  'source_identity':{'source':source,'checkpoint_sha256':RFD3_WEIGHT_SHA},
                  'project_implementation_sha256':file_sha(root/'src/retro_gan/models/joint_diffusion.py')}
            protocol['backend_resource_gates']={'rfd3na':gate}
            plan=build_plan(protocol);self.assertEqual(validate_main_plan(plan)['attempts'],plan['attempts'])
            for missing in (True,False):
                changed=copy.deepcopy(plan)
                if missing:del changed['protocol']['backend_resource_gates']['rfd3na']
                else:changed['protocol']['backend_resource_gates']['rfd3na']['status']='failed'
                with self.subTest(missing=missing),self.assertRaisesRegex(ValueError,'resource gate is unavailable'):
                    validate_main_plan(changed)
            e['exit_code']=1;execution.write_text(json.dumps(e));gate['execution']['sha256']=file_sha(execution)
            with self.assertRaisesRegex(ValueError,'lacks successful'):validate_main_plan(build_plan(protocol))

    def setUp(self):
        self.parent={'protein_chain':'B','protein_residue_offset':0,'rt_length':1}
        self.atoms={('B',1,name):atom('ALA',name,[float(i),1.,2.]) for i,name in enumerate(['N','CA','C','O','CB','OXT'])}
        self.atoms.update({('A',1,name):atom('G',name,[float(i),3.,4.]) for i,name in enumerate(['P',"C1'","C4'","O3'",'N9'])})

    def test_new_identity_removes_old_sidechains_and_preserves_RNA_and_backbone_exactly(self):
        original=copy.deepcopy(self.atoms)
        redesigned,removed=scaffold_atoms(self.atoms,self.parent,'W')
        self.assertNotIn(('B',1,'CB'),redesigned)
        self.assertIn(('B',1,'OXT'),redesigned)
        self.assertEqual(redesigned[('B',1,'CA')]['residue'],'TRP')
        audit=verify_scaffold(self.atoms,redesigned,self.parent,'W')
        self.assertEqual(audit['RNA_atoms_exactly_preserved'],5)
        self.assertEqual(audit['protein_backbone_atoms_preserved'],5)
        self.assertEqual(removed,[['B',1,'CB']])
        self.assertEqual(self.atoms,original)
        inputs,_=scaffold_atoms(self.atoms,self.parent,native_input=True)
        self.assertNotIn(('B',1,'OXT'),inputs)

    def test_old_sidechain_or_any_RNA_coordinate_change_is_rejected(self):
        redesigned,_=scaffold_atoms(self.atoms,self.parent,'W')
        stale={**redesigned,('B',1,'CB'):self.atoms[('B',1,'CB')]}
        with self.assertRaisesRegex(ValueError,'stale side chains'):verify_scaffold(self.atoms,stale,self.parent,'W')
        moved=copy.deepcopy(redesigned);moved[('A',1,'P')]['xyz'][0]+=.001
        with self.assertRaisesRegex(ValueError,'coordinates'):verify_scaffold(self.atoms,moved,self.parent,'W')
        for sequence in ['WW','X','']:
            with self.assertRaises(ValueError):scaffold_atoms(self.atoms,self.parent,sequence)

    def test_native_PDB_cannot_silently_round_geometry(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path=Path(directory)/'input.pdb';write_exact_pdb(self.atoms,path)
            lines=path.read_text().splitlines()[:-1]
            self.assertEqual([int(line[6:11]) for line in lines],list(range(1,len(lines)+1)))
            moved=copy.deepcopy(self.atoms);moved[('A',1,'P')]['xyz'][0]=.12345
            with self.assertRaisesRegex(ValueError,'round parent coordinates'):write_exact_pdb(moved,path)

    def test_parent_case_seed_and_successful_pinned_execution_are_all_bound(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            path=Path(directory)/'execution.json'
            execution={'adapted':False,'exit_code':0,'source':{'commit':FOUNDRY_COMMIT},'samples':1,'seed':23,'steps':200,
                'checkpoint':{'sha256':RFD3_WEIGHT_SHA,'source_url':CHECKPOINT_URL,'bytes':CHECKPOINT_BYTES},
                'case':{'kind':'synthetic_joint','parser_fixture_sha256':PARSER_FIXTURE_SHA,'expected_polymers':{'protein':1,'rna':1},
                    'specification':{'input':'parser_template.pdb','contig':'1-1R,/0,1-1','length':'2-2','select_fixed_atoms':False,'select_unfixed_sequence':True}}}
            expected={'case_id':'case_one','seed':23,'condition':'rfd3na_unchanged','mode':'joint'}
            parent={**expected,'rt_length':1,'rna_length':1,'planned_attempts_sha256':'plan','execution_receipt_path':str(path)}
            def write_current(data):
                path.write_text(json.dumps(data));parent['execution_receipt_sha256']=file_sha(path)
            write_current(execution);validate_parent_identity(parent,expected,'plan',200)
            for key,value in [('case_id','another_case'),('seed',41),('condition','another_model')]:
                changed={**parent,key:value}
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'Parent metadata'):
                    validate_parent_identity(changed,expected,'plan',200)
            for bad in [{**execution,'exit_code':1},{**execution,'adapted':True},{**execution,'seed':17},
                        {**execution,'checkpoint':{**execution['checkpoint'],'sha256':'other'}}]:
                write_current(bad)
                with self.assertRaisesRegex(ValueError,'successful pinned unchanged'):validate_parent_identity(parent,expected,'plan',200)
            write_current(execution)
            with self.assertRaisesRegex(ValueError,'sampling budget'):validate_parent_identity(parent,expected,'plan',100)

    def test_conversion_failure_keeps_validated_reused_RNA_without_fallback_protein(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory)
            parent={**self.parent,'generator':'rfd3na_unchanged','mode':'joint','valid':True,
                'rna_chain':'A','rna_residue_offset':0,'rna_sequence':'G','rna_sha256':digest('G'),'rna_length':1}
            planned={'design_id':'development:cascade','parent_attempt_id':'development:parent','mode':'joint_redesign',
                'rt_length':1,'rna_length':1,'generator':'rfd3na_ligandmpnn'}
            args=SimpleNamespace(source=root,checkpoint=root/'weights',checkpoint_receipt=root/'manifest',
                development_run=root/'parent',planned=None,attempt_id=None,parent_records=None,output=root/'output',threads=1)
            with patch('retro_gan.models.joint_ligandmpnn.verify_release',return_value={}), \
                 patch('retro_gan.models.joint_ligandmpnn.development_parent',return_value=(planned,parent)), \
                 patch('retro_gan.models.joint_ligandmpnn.validate_parent_identity'), \
                 patch('retro_gan.models.joint_ligandmpnn.structure_atoms',return_value=self.atoms), \
                 patch('retro_gan.models.joint_ligandmpnn.write_exact_pdb',side_effect=ValueError('would round parent coordinates')), \
                 patch('retro_gan.models.joint_ligandmpnn.subprocess.run') as sampling:
                run(args)
                sampling.assert_not_called()
            record=json.loads((args.output/'attempt.json').read_text())
            self.assertFalse(record['valid']);self.assertIsNone(record['rt_sequence'])
            self.assertEqual(record['rna_sequence'],'G');self.assertEqual(record['rna_sha256'],digest('G'))
            self.assertTrue(record['rna_length_matches_expected'])
            self.assertTrue(record['reused_RNA_verified_from_parent_structure'])
            self.assertIn('would round parent coordinates',record['error'])

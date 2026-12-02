import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from retro_gan.models.joint_diffusion import (
    CHECKPOINT_URL, PARSER_FIXTURE_SHA, file_sha, summarize_atoms, validate_case, verify_checkpoint,
)


def atom_records():
    return [('A','1','ALA',a,(1.,2.,3.)) for a in ['N','CA','C','O']] + [
        ('B','1','G',a,(4.,5.,6.)) for a in ['P',"C1'","C4'","O3'"]]


class JointOutputChecks(unittest.TestCase):
    def test_two_sequences_and_coordinates_required(self):
        result=summarize_atoms(atom_records(),{'protein':1,'rna':1})
        self.assertTrue(result['valid_two_polymer_design'])
        self.assertEqual([x['sequence'] for x in result['chains']],['A','G'])
        for records in [atom_records()[:4], atom_records()[4:], [], atom_records()[:-1]]:
            with self.subTest(records=records):
                self.assertFalse(summarize_atoms(records,{'protein':1,'rna':1})['valid_two_polymer_design'])

    def test_unknown_identity_nonfinite_and_extra_chain_not_hidden(self):
        cases=[atom_records()+[('C','1','HOH','O',(1,2,3))],
               [(c,i,'UNK' if c=='B' else r,a,x) for c,i,r,a,x in atom_records()],
               [(c,i,r,a,(float('nan'),2,3)) for c,i,r,a,x in atom_records()],
               atom_records()+[atom_records()[0]]]
        for records in cases:
            with self.subTest(records=records):
                self.assertFalse(summarize_atoms(records,{'protein':1,'rna':1})['valid_two_polymer_design'])

    def test_case_must_explicitly_generate_both_partners(self):
        case={'parser_fixture_sha256':PARSER_FIXTURE_SHA,'kind':'synthetic_joint','expected_polymers':{'protein':80,'rna':40},
              'specification':{'input':'parser_template.pdb','length':'120-120','contig':'40-40R,/0,80-80','select_unfixed_sequence':True,'select_fixed_atoms':False}}
        validate_case(case)
        for key,value in [('select_fixed_atoms',True),('select_unfixed_sequence',False),('contig','40-40R,/0,A1-80'),('input','native.pdb')]:
            changed=copy.deepcopy(case);changed['specification'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_case(changed)

    def test_explicit_monomer_case_does_not_change_joint_requirements(self):
        case={'parser_fixture_sha256':PARSER_FIXTURE_SHA,'kind':'synthetic_monomer','expected_polymers':{'rna':40},
              'specification':{'input':'parser_template.pdb','length':'40-40','contig':'40-40R','select_unfixed_sequence':True,'select_fixed_atoms':False}}
        validate_case(case)
        case['kind']='synthetic_joint'
        with self.assertRaises(ValueError):validate_case(case)
        records=[(c,'3' if c=='A' else i,r,a,x) for c,i,r,a,x in atom_records()]
        result=summarize_atoms(records,{'protein':1,'rna':1})
        self.assertEqual(result['chains'][0]['residue_offset'],2)

    def test_weight_tampering_rejected(self):
        scratch=Path(__file__).resolve().parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory);weight=root/'weight';weight.write_bytes(b'official')
            receipt=root/'receipt.json';receipt.write_text(json.dumps({'source_url':CHECKPOINT_URL,'bytes':8,'sha256':file_sha(weight)}))
            with patch('retro_gan.models.joint_diffusion.CHECKPOINT_BYTES',8):
                verify_checkpoint(weight,receipt)
                weight.write_bytes(b'modified')
                with self.assertRaises(ValueError):verify_checkpoint(weight,receipt)

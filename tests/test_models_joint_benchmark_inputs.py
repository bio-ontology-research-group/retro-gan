import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from retro_gan.models.joint_benchmark_inputs import fixture_lines, alternate_lines, renumber_atom_serials
from retro_gan.models.joint_rfd4 import placeholder_pdb
from retro_gan.models.joint_diffusion import file_sha

class PhysicalFixtureGate(unittest.TestCase):
    def test_prefix_coverage_hash_and_monomer_contract(self):
        scratch=Path(__file__).parents[1]/'outputs';scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory)
            lines=placeholder_pdb(3,2).splitlines()
            records=[];hashes={}
            for polymer,chain,n in [('protein','A',3),('rna','B',2)]:
                path=root/(polymer+'.pdb')
                # Real public fixtures restart serials at 1 separately for each polymer file.
                source=renumber_atom_serials([x for x in lines if x.startswith('ATOM') and x[21]==chain])
                path.write_text('\n'.join(source)+'\n')
                hashes[polymer]=file_sha(path)
                records.append({'polymer':polymer,'length':n,'sha256':hashes[polymer]})
            (root/'manifest.json').write_text(json.dumps({'sources':records}))
            with patch('retro_gan.models.joint_benchmark_inputs.FIXTURE_HASHES',hashes):
                for expected in [{'protein':2,'rna':2},{'protein':2},{'rna':2}]:
                    actual,_=fixture_lines(root,expected)
                    self.assertEqual([int(x[6:11]) for x in actual],list(range(1,len(actual)+1)))
                    self.assertEqual({(x[21],int(x[22:26])) for x in actual},
                        {(('A' if k=='protein' else 'B'),i) for k,n in expected.items() for i in range(1,n+1)})
                    changed,counts=alternate_lines(actual)
                    self.assertEqual([int(x[6:11]) for x in changed],list(range(1,len(changed)+1)))
                    self.assertEqual(set(counts),set(expected))
                    self.assertEqual({x[21] for x in changed},{x[21] for x in actual})
                for invalid in [{},{'protein':0},{'protein':True},{'rna':3}]:
                    with self.assertRaises(ValueError):fixture_lines(root,invalid)
                (root/'protein.pdb').write_text('tampered')
                with self.assertRaisesRegex(ValueError,'hash mismatch'):fixture_lines(root,{'protein':1})

    def test_serial_repair_preserves_all_coordinate_and_identity_columns(self):
        source=[line for line in placeholder_pdb(2,2).splitlines() if line.startswith('ATOM')]
        source=[line[:6]+'    1'+line[11:] for line in source]
        repaired=renumber_atom_serials(source)
        self.assertEqual([int(x[6:11]) for x in repaired],list(range(1,len(source)+1)))
        for old,new in zip(source,repaired):
            self.assertEqual(old[:6]+old[11:],new[:6]+new[11:])

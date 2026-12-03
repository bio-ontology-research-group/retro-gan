import importlib.util
from pathlib import Path
import tempfile
import unittest

PATH = Path(__file__).parents[1] / 'scripts/prepare_experimental_fragments.py'
spec = importlib.util.spec_from_file_location('experimental_fragments', PATH)
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)


class ExperimentalFragmentTests(unittest.TestCase):
    def fixture(self):
        case = {'chains': [
            {'canonical_chain': 'A', 'original_label_chain': 'P', 'observed_residue_positions': [1],
             'deposited_sequence': 'A', 'deposited_length': 1, 'unobserved_residue_positions': []},
            {'canonical_chain': 'B', 'original_label_chain': 'R', 'observed_residue_positions': [1],
             'deposited_sequence': 'A', 'deposited_length': 1, 'unobserved_residue_positions': []}]}
        atoms = {}; reference = {}
        for original, canonical, residue, names in [('P', 'A', 'ALA', ['N', 'CA', 'C', 'O']),
                                                   ('R', 'B', 'A', sorted(module.REQUIRED['B'] | {'OP1', 'OP2'} | set(module.RNA_BASE['A'].split())))]:
            for i, name in enumerate(names):
                row = {'chain': original, 'position': 1, 'atom': name, 'residue': residue,
                       'element': name[0], 'xyz': [float(i), 1., 2.], 'occupancy': 1., 'bfactor': 12.}
                atoms[(original, 1, name)] = row
                reference[(canonical, 1, name)] = {'source_label_chain': original, 'residue_name': residue,
                                                  'element': row['element'], 'xyz': row['xyz'], 'occupancy': 1.}
        return case, atoms, reference

    def test_split_independent_of_iteration_order(self):
        names = ['Ec83_development', 'Eco8', 'Kva2_IX', 'Eco7_Ec78', 'ATPase_associated_IA']
        a = module.assignments(names)
        self.assertEqual(a, module.assignments(reversed(names)))
        self.assertEqual(a, {'Ec83_development': 'train', 'Eco7_Ec78': 'train',
                             'ATPase_associated_IA': 'train', 'Kva2_IX': 'validation', 'Eco8': 'evaluation'})

    def test_missing_sidechain_is_preserved_not_completed(self):
        case, atoms, ref = self.fixture()
        selected, mapping, chains, missing, backbone = module.extract(case, atoms, ref)
        self.assertEqual(missing[0]['missing_atoms'], ['CB'])
        self.assertEqual(len(missing), 1)
        self.assertFalse(backbone)
        self.assertNotIn(('A', 1, 'CB'), selected)
        self.assertNotIn('OXT', mapping[0]['expected_canonical_heavy_atoms'])
        self.assertNotIn('OP3', mapping[-1]['expected_canonical_heavy_atoms'])
        self.assertEqual([x['sequence'] for x in chains], ['A', 'A'])
        with tempfile.TemporaryDirectory(dir=PATH.parents[1] / 'work') as directory:
            module.serialize_pdb(selected, Path(directory) / 'input.pdb')

    def test_changed_observed_coordinate_rejected(self):
        case, atoms, ref = self.fixture()
        ref[('A', 1, 'N')] = {**ref[('A', 1, 'N')], 'xyz': [99., 1., 2.]}
        with self.assertRaisesRegex(ValueError, 'disagrees'):
            module.extract(case, atoms, ref)

    def test_internal_gap_rejected(self):
        case, atoms, ref = self.fixture()
        atoms[('P', 3, 'N')] = {**atoms[('P', 1, 'N')], 'position': 3}
        with self.assertRaisesRegex(ValueError, 'Internal unresolved'):
            module.extract(case, atoms, ref)

    def test_lossy_coordinate_serialization_rejected(self):
        case, atoms, ref = self.fixture()
        selected, *_ = module.extract(case, atoms, ref)
        selected[('A', 1, 'N')]['xyz'] = [0.00001, 1., 2.]
        with tempfile.TemporaryDirectory(dir=PATH.parents[1] / 'work') as directory:
            with self.assertRaisesRegex(ValueError, 'serialization changed'):
                module.serialize_pdb(selected, Path(directory) / 'input.pdb')


if __name__ == '__main__': unittest.main()

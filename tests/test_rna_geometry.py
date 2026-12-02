from types import SimpleNamespace
from unittest.mock import patch

import pytest

from retro_gan.evaluation import rna_geometry as rg


def fixture():
    atoms = {}
    for position, name in [(101, 'A'), (103, 'U'), (104, 'G'), (105, 'C'), (106, 'PSU')]:
        names = set(rg.BASE_ATOMS.get(name, {'N1'})) | {"C1'"}
        if position == 104:
            names.remove('N2')
        if position == 105:
            names.remove("C1'")
        for atom in names:
            atoms['R', position, atom] = {'chain': 'R', 'position': position,
                'residue': name, 'atom': atom, 'element': atom[0],
                'xyz': [float(position), 0., 0.], 'occupancy': 1., 'altloc': ''}
    return atoms


def test_coverage_retains_gaps_unknowns_and_distinct_stacking_missingness():
    inventory, _ = rg.residue_inventory(fixture(), [('R', 107, 'N1')], 'R', 100)
    assert [r['mapped_position'] for r in inventory] == [1, 3, 4, 5, 6, 7]
    assert [r['source_position'] for r in inventory if r['pair_eligible']] == [101, 103, 105]
    assert [r['source_position'] for r in inventory if r['stacking_eligible']] == [101, 103]
    assert inventory[2]['missing_base_heavy_atoms'] == ['N2']
    assert inventory[4]['unassessable_reason'] == 'unsupported_or_ambiguous_chemistry'
    assert inventory[5]['unassessable_reason'] == 'all_atoms_discarded'
    with pytest.raises(ValueError, match='absent'):
        rg.residue_inventory(fixture(), [], 'wrong')
    with pytest.raises(ValueError, match='nonpositive'):
        rg.residue_inventory(fixture(), [], 'R', 101)


class Backend:
    AtomArray = staticmethod(lambda length: SimpleNamespace())

    def base_pairs(self, array, **kwargs):
        assert kwargs == {'min_atoms_per_base': 3, 'unique': False}
        assert sorted(set(array.res_id)) == [101, 103, 105]
        # Deliberately use noncontiguous original residue IDs and actual atom offsets.
        starts = [array.res_id.index(position) for position in (101, 103, 105)]
        return [[starts[0], starts[1]], [starts[1], starts[2]]]

    def base_stacking(self, array, **kwargs):
        assert kwargs == {'min_atoms_per_base': 3}
        assert sorted(set(array.res_id)) == [101, 103]
        return [[0, array.res_id.index(103)]]


def test_edges_map_to_original_residues_without_filling_gaps_or_unique_partner_selection():
    inventory, groups = rg.residue_inventory(fixture(), [], 'R', 100)
    report = rg.native_graph(Backend(), inventory, groups, 'pairs')
    assert [[e['mapped_position'] for e in edge['endpoints']] for edge in report['edges']] == [[1, 3], [3, 5]]
    assert report['involved_residues'] == 3
    assert report['fraction_of_eligible_residues'] == 1.
    stack = rg.native_graph(Backend(), inventory, groups, 'stacking')
    assert stack['eligible_residues'] == 2
    assert stack['edges'][0]['endpoints'][1]['source_position'] == 103


def test_library_failure_is_not_a_zero_edge_result():
    inventory, groups = rg.residue_inventory(fixture(), [], 'R')
    backend = Backend()
    backend.base_pairs = lambda *a, **kw: (_ for _ in ()).throw(ValueError('bad geometry'))
    result = rg.native_graph(backend, inventory, groups, 'pairs')
    assert result['status'] == 'unassessable_library_error'
    assert result['edges'] is None and result['fraction_of_eligible_residues'] is None
    backend.base_pairs = lambda *a, **kw: [[1, 2]]  # Not residue-start offsets.
    assert rg.native_graph(backend, inventory, groups, 'pairs')['edges'] is None


def test_pinned_backend_rejects_wrong_source_and_version():
    for version, digest in [('1.7.0', rg.BASEPAIRS_SHA256), ('1.6.0', 'wrong')]:
        with patch.object(rg.importlib.metadata, 'version', return_value=version), \
             patch.object(rg.importlib, 'import_module', return_value=object()), \
             patch.object(rg.inspect, 'getsourcefile', return_value=__file__), \
             patch.object(rg, 'sha', return_value=digest):
            with pytest.raises(ValueError, match='reviewed'):
                rg.pinned_backend()


def test_assessment_keeps_reader_discard_policy_and_gap_coverage():
    with patch.object(rg, 'pinned_backend', return_value=(Backend(), {'version': 'test double'})), \
         patch.object(rg, 'read_atoms', return_value=(fixture(), [('R', 107, 'N1')])), \
         patch.object(rg.inspect, 'getsourcefile', return_value=__file__), \
         patch.object(rg, 'sha', return_value='test hash'):
        result = rg.assess('unused', 'R', 100)
    assert result['observed_residues'] == 5
    assert result['internal_unobserved_intervals'] == [
        {'source_start': 102, 'source_end': 102, 'mapped_start': 2, 'mapped_end': 2}]
    assert result['discarded_atom_keys'] == [['R', 107, 'N1']]
    assert result['policy']['hydrogens_added'] is False
    assert result['policy']['terminal_missingness'] == 'unknown_without_external_sequence_mapping'

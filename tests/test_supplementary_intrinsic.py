import importlib
from pathlib import Path

import pytest


@pytest.fixture
def intrinsic(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts'))
    return importlib.import_module('prepare_supplementary_intrinsic')


def test_swapped_pair_has_sequence_comparison_without_joint_pose(intrinsic):
    refs = {'source': ({'study_split': 'train'}, {}, {'protein': 'AAA', 'rna': 'ACG'})}
    row = {'case_id': 'source', 'mode': 'partner_swap', 'structure_path': None, 'rt_sequence': 'AAG',
           'rna_sequence': 'ACG', 'searchable': {'protein': True, 'rna': True}}
    intrinsic.verify_row(row, refs)
    assert row['geometry'] is None
    assert row['known_template_geometry'] == {}
    assert row['known_template_sequence']['source']['comparisons']['rna']['exact_sequence_match']
    assert row['structure_sequence_verification'] == 'no_joint_generator_pose_for_derived_pair'
    row['structure_path'] = 'unexpected.cif'
    with pytest.raises(ValueError, match='no joint generator coordinates'):
        intrinsic.verify_row(row, refs)


def test_monomer_pose_compares_only_its_observed_anchor_subset(intrinsic, monkeypatch):
    atoms = {('B', i, "C4'"): {'residue': 'A', 'xyz': xyz} for i, xyz in
             enumerate([(0, 0, 0), (1, 0, 0), (0, 1, 0)], 1)}
    monkeypatch.setattr(intrinsic, 'mapped_structure', lambda _: atoms)
    refs = {'same': ({'study_split': 'train'}, atoms, {'protein': 'AAA', 'rna': 'AAA'}),
            'other': ({'study_split': 'evaluation'}, atoms, {'protein': 'AAA', 'rna': 'AAAU'})}
    row = {'case_id': 'same', 'mode': 'rna_only', 'structure_path': 'rna.cif', 'rna_sequence': 'AAA',
           'searchable': {'protein': False, 'rna': True}, 'sequence_issues': {},
           'planned_length_audit': {'rt': {'matches_plan': False}, 'rna': {'matches_plan': True}}}
    intrinsic.verify_row(row, refs)
    assert set(row['geometry']['chains']) == {'B'}
    assert 'RNA_RT_distinct_residue_contacts_4p5A' not in row['geometry']
    assert row['full_planned_lengths'] and row['sequence_issues']['protein'] == 'polymer_not_requested_in_monomer'
    assert row['known_template_geometry']['same']['metrics']['mapped_anchors'] == 3
    assert row['known_template_geometry']['same']['metrics']['RMSD_angstrom'] == pytest.approx(0, abs=1e-12)
    assert 'other' not in row['known_template_geometry']

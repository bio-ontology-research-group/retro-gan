"""Experimental evidence cannot bypass the primary gate or invent missing atoms."""
import copy

import pytest

from retro_gan.models import experimental_rfd4_training as module


def inventory():
    cases = []
    for name, split in module.ASSIGNMENTS.items():
        cases.append({'case_id': name, 'evaluation_group': name, 'study_split': split,
                      'evidence_type': 'experimental_observed_fragment', 'previously_exposed': True,
                      'missing_required_backbone_atoms': [], 'chains': [
                          {'canonical_chain': 'A', 'polymer': 'protein', 'length': 2,
                           'sequence': 'AG', 'source_positions': [4, 5], 'internal_gaps': []},
                          {'canonical_chain': 'B', 'polymer': 'rna', 'length': 2,
                           'sequence': 'AU', 'source_positions': [10, 11], 'internal_gaps': []}]})
    return {'study_id': module.STUDY, 'status': 'observed_atom_inventory_complete_native_gate_pending',
            'all_groups_previously_exposed': True, 'primary_catalog_protocol_unchanged': True,
            'coordinates_imputed': False, 'qualified_teacher_labels_created': False, 'cases': cases}


def protocol():
    return {'study_id': module.STUDY, 'unseen_generalization_claim': False,
            'partition': {'assignments': module.ASSIGNMENTS}, 'training_proposal': {'learning_rate': 1e-5}}


def test_separate_experimental_gate_rejects_forged_teacher_labels_and_split_changes():
    value = inventory(); assert len(module.validate_inventory(value, protocol())) == 5
    for key, bad in [('filter_pass', True), ('pair_id', 'invented'), ('split', 'train'),
                     ('study_split', 'evaluation'), ('previously_exposed', False)]:
        changed = copy.deepcopy(value); changed['cases'][0][key] = bad
        with pytest.raises(ValueError): module.validate_inventory(changed, protocol())
    changed = copy.deepcopy(value); changed['cases'][1]['evaluation_group'] = changed['cases'][0]['evaluation_group']
    with pytest.raises(ValueError): module.validate_inventory(changed, protocol())


def test_unresolved_internal_gap_cannot_be_deleted_and_concatenated():
    changed = inventory(); changed['cases'][0]['chains'][0]['source_positions'] = [4, 6]
    with pytest.raises(ValueError, match='concatenated'): module.validate_inventory(changed, protocol())


def test_observed_coordinate_gate_rejects_invention_motion_and_nonterminal_deletion():
    expected = {('A', 1, 'CA'): ('ALA', (1., 2., 3.)), ('A', 1, 'OXT'): ('ALA', (4., 5., 6.))}
    assert module.verify_observed_atoms(expected, expected) == []
    partial = {('A', 1, 'CA'): expected[('A', 1, 'CA')]}
    assert module.verify_observed_atoms(partial, expected, allow_terminal_removal=True) == [('A', 1, 'OXT')]
    with pytest.raises(ValueError): module.verify_observed_atoms(partial, expected)
    with pytest.raises(ValueError): module.verify_observed_atoms({('A', 1, 'OXT'): expected[('A', 1, 'OXT')]}, expected, allow_terminal_removal=True)
    invented = {**expected, ('A', 1, 'CB'): ('ALA', (0., 0., 0.))}
    with pytest.raises(ValueError, match='invented'): module.verify_observed_atoms(invented, expected)
    moved = {**expected, ('A', 1, 'CA'): ('ALA', (2., 2., 3.))}
    with pytest.raises(ValueError, match='altered'): module.verify_observed_atoms(moved, expected)


def test_canonical_missing_atoms_exclude_optional_terminal_chemistry():
    vocab = {'LYS': ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD', 'CE', 'NZ', 'OXT'],
             'A': ['P', "C1'", 'OP1', 'OP2', 'OP3', 'N9']}
    rows = [{'canonical_chain': 'A', 'canonical_residue': 1, 'residue_name': 'LYS',
             'atom_names': ['N', 'CA', 'C', 'O', 'CB', 'CG', 'CD'], 'missing_canonical_heavy_atoms': ['CE', 'NZ']},
            {'canonical_chain': 'B', 'canonical_residue': 1, 'residue_name': 'A',
             'atom_names': ['P', "C1'", 'OP1', 'OP2', 'N9'], 'missing_canonical_heavy_atoms': []}]
    assert module.residue_completeness(rows, vocab) == {('A', 1): ['CE', 'NZ']}
    rows[0]['missing_canonical_heavy_atoms'] = []
    with pytest.raises(ValueError, match='disagree'): module.residue_completeness(rows, vocab)


def prepared_inventory():
    source = inventory()
    rows = [{'case_id': c['case_id'], 'source_case': c, 'split': c['study_split'],
             'native_CPU_gate': {'status': 'actual_native_AE_and_modality_loss_gates_passed'}} for c in source['cases']]
    return source, {'study_id': module.STUDY, 'status': 'experimental_observed_fragment_CPU_AE_gate_passed',
                    'shared_engine_sha256': module.ENGINE_SHA, 'protocol': module.engine.PROTOCOL,
                    'all_groups_previously_exposed': True, 'primary_catalog_qualification_used': False,
                    'cases': [r for r in rows if r['split'] != 'evaluation'],
                    'evaluation_cases': [r for r in rows if r['split'] == 'evaluation']}


def test_evaluation_group_never_enters_shared_training_engine():
    source, prepared = prepared_inventory(); module.validate_prepared(prepared, source, protocol())
    prepared['cases'].append(prepared['evaluation_cases'].pop())
    with pytest.raises(ValueError, match='Evaluation group'): module.validate_prepared(prepared, source, protocol())


def test_native_failure_cannot_be_declared_eligible():
    source, prepared = prepared_inventory()
    prepared['cases'][0]['native_CPU_gate']['status'] = 'failed'
    with pytest.raises(ValueError, match='AE gate'): module.validate_prepared(prepared, source, protocol())


def test_shared_engine_source_is_the_reviewed_unchanged_engine():
    assert module.file_sha(module.engine.__file__) == module.ENGINE_SHA

import hashlib
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('generated_rf3', Path(__file__).parents[1] / 'scripts/prepare_rfd4_seed17_rf3.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)


def fixture():
    sequences = {'A': 'A' * 585, 'B': 'C' * 129}
    geometry = {'chains': {c: {'sequence': s, 'contiguous_from_one': True, 'backbone_bond_outliers': 23 if c == 'B' else 0} for c, s in sequences.items()}}
    verified = [{'chain': c, 'sequence': s, 'sequence_sha256': hashlib.sha256(s.encode()).hexdigest(), 'polymer': 'protein' if c == 'A' else 'rna', 'residue_offset': 0} for c, s in sequences.items()]
    return geometry, verified


def test_preserves_defective_draw_but_inputs_only_sequences():
    geometry, verified = fixture(); payload = m.sequence_payload(geometry, verified)
    assert set(payload) == {'version', 'sequences'}
    assert payload['sequences'][0]['protein']['msa'] == 'empty'
    assert len(payload['sequences'][1]['rna']['sequence']) == 129
    assert geometry['chains']['B']['backbone_bond_outliers'] == 23
    verified[1]['sequence'] = 'A' * 129
    with pytest.raises(ValueError):m.sequence_payload(geometry, verified)


def test_refolding_selection_cannot_substitute_seed():
    row = {'design_id': m.DESIGN_ID, 'independent_refolding_selected': True, 'seed': 17, 'rt_length': 585, 'rna_length': 129}
    plan = {'attempts': [row], 'fixed_refolding_attempt_count': 104}
    assert m.selected_attempt(plan) == row
    row['seed'] = 23
    with pytest.raises(ValueError):m.selected_attempt(plan)

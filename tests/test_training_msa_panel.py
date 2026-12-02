import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('panel', Path(__file__).parents[1] / 'scripts/prepare_boltz_training_msa_panel.py')
m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def hit(query, target, key):
    return {'target': 'rt_' + key, 'qlen': str(len(query)), 'tlen': str(len(target)), 'qstart': '1', 'qend': str(len(query)), 'tstart': '1', 'tend': str(len(target)), 'qaln': query, 'taln': target, 'evalue': '1e-10'}


def test_validation_own_query_is_not_added_to_donor_database():
    query = 'ACDE';target = 'ACDF';key = m.frozen.seqsha(target)
    donors = {key: {'sequence': target}}
    rows = m.build_case(query, donors, [hit(query, target, key)])
    assert len(rows) == 1 and rows[0]['rt_sha256'] == key
    assert m.frozen.seqsha(query) not in donors
    assert m.build_case(query, donors, []) == []


def test_own_training_query_removed_from_donor_rows_but_foreign_target_rejected():
    query = 'ACDE';key = m.frozen.seqsha(query);donors = {key: {'sequence': query}}
    assert m.build_case(query, donors, [hit(query, query, key)]) == []
    with pytest.raises(ValueError, match='outside frozen TRAIN'):
        m.build_case(query, donors, [hit(query, query, 'foreign')])

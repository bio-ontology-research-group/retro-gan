import pytest
from retro_gan.evaluation.splits import components, clustered_split, audit_split, SplitError


def row(i, rt=None, rna=None, **kwargs):
    return dict(pair_id=str(i), rt_sequence=rt or 'PROTEIN'+str(i), rna_sequence=rna or 'RNA'+str(i), **kwargs)


def test_transitive_two_sided_components():
    records = [row(0, rt='A', rna='G'), row(1, rt='A', rna='C'), row(2, rt='B', rna='C'), row(3)]
    assert sorted(map(len, components(records))) == [1, 3]
    with pytest.raises(SplitError, match='leakage'):
        audit_split(records, ['train', 'train', 'test', 'validation'])


def test_provided_rna_homology_unions_distinct_sequences():
    records = [row(i, rna_cluster='shared' if i < 2 else str(i), rt_cluster=str(i)) for i in range(30)]
    assignments, info = clustered_split(records, require_homology=True)
    assert assignments[0] == assignments[1]
    assert info['homology_generalization_claim_allowed']
    assert assignments == clustered_split(records, require_homology=True)[0]


def test_one_connected_component_refused():
    records = [row(i, rt='ONE') for i in range(30)]
    with pytest.raises(SplitError, match='Only 1'):
        clustered_split(records)


def test_exact_only_never_claims_homology_generalization():
    records = [row(i) for i in range(30)]
    _, info = clustered_split(records)
    assert not info['homology_generalization_claim_allowed']
    with pytest.raises(SplitError, match='homology clusters'):
        clustered_split(records, require_homology=True)


def test_source_holdout_moves_shared_partner_component():
    records = [row(i, source_release='other') for i in range(40)]
    records[0]['source_release'] = 'holdout'
    records[1]['rt_sequence'] = records[0]['rt_sequence']
    records[2]['source_release'] = 'holdout'
    records[3]['source_release'] = 'holdout'
    assignments, _ = clustered_split(records, holdout_source='holdout')
    assert assignments[0] == assignments[1] == 'test'
    assert all(s == 'test' for r, s in zip(records, assignments) if r['source_release'] == 'holdout')


def test_tiny_splits_refused():
    with pytest.raises(SplitError, match='requires at least'):
        clustered_split([row(i) for i in range(8)])

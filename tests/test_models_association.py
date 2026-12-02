import itertools
import json
import numpy as np
import pytest
from retro_gan.evaluation.retrieval import query_metrics, evaluate_retrieval
from retro_gan.models.features import RidgePairScorer, sequence_features
from retro_gan.models.baseline import load_pairs, table, family_scores


def test_ties_equal_exhaustive_permutations():
    positives = np.array([True, True, False, False])
    expected_mrr = []
    expected_hit = []
    for perm in itertools.permutations(range(4)):
        found = [i+1 for i, j in enumerate(perm) if positives[j]]
        expected_mrr.append(1/min(found))
        expected_hit.append(float(min(found) <= 1))
    metrics = query_metrics([0., 0., 0., 0.], positives)
    assert metrics['mrr'] == pytest.approx(np.mean(expected_mrr))
    assert metrics['hit@1'] == pytest.approx(np.mean(expected_hit))
    assert metrics['recall@1'] == pytest.approx(.25)
    assert metrics['recall@5'] == 1.


def test_near_ties_do_not_double_count_recall():
    result = query_metrics([1., 1.-1e-12, 0.], [True, True, False])
    assert result['recall@1'] == .5
    assert result['recall@5'] == 1.
    assert all(0 <= x <= 1 for x in result.values())


def test_group_count_validation():
    with pytest.raises(ValueError, match='query_groups'):
        evaluate_retrieval(np.eye(2), np.eye(2, dtype=bool), ['one'])


def test_multiple_native_rnas_no_false_negative():
    rows = [dict(rt_sequence='A', rna_sequence='G', rt_clade='c', rna_family='f'),
            dict(rt_sequence='A', rna_sequence='C', rt_clade='c', rna_family='f'),
            dict(rt_sequence='B', rna_sequence='C', rt_clade='d', rna_family='f')]
    tab = table(rows)
    assert tab[2][0].sum() == 2
    assert tab[2].sum() == 3
    scores = family_scores(tab, tab)
    assert scores.shape == (2, 2)
    assert (scores[0] == 2).all()


def test_ridge_learns_cross_partner_map():
    x = np.eye(4)
    y = np.eye(4)[[1, 3, 0, 2]]
    model = RidgePairScorer(.01).fit(x, y, np.eye(4, dtype=bool))
    assert np.array_equal(model.predict(x, y).argmax(axis=1), np.arange(4))
    # Multiple observed partners are averaged, not negated.
    labels = np.eye(4, dtype=bool)
    labels[0, 1] = True
    model.fit(x, y, labels)
    scores = model.predict(x[:1], y)[0]
    assert scores[0] == pytest.approx(scores[1], abs=.01)


def test_activity_and_unverified_proteins_excluded_by_default(tmp_path):
    base = dict(pair_id='a', rt_sequence='ACDE', rna_sequence='ACGU', evidence_type='genomic_association', full_length_known=False)
    path = tmp_path/'pairs.jsonl'
    rows = [base, dict(base, pair_id='b', evidence_type='measured_activity', full_length_known=True),
            dict(base, pair_id='c', full_length_known=True)]
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    selected, counts = load_pairs(path)
    assert [r['pair_id'] for r in selected] == ['c']
    assert counts['excluded_evidence'] == 1
    assert counts['excluded_unverified_full_length'] == 1
    selected, _ = load_pairs(path, allow_partial=True)
    assert len(selected) == 2


def test_sequence_feature_determinism():
    x = sequence_features(['ACGUACGU', 'ACGUACGU'], 'rna')
    assert np.array_equal(x[0], x[1])
    assert np.isfinite(x).all()


def test_token_batch_padding_budget_and_length_guard():
    from retro_gan.models.embeddings import token_batches
    sequences = ['A'*20, 'A'*5, 'A'*21, 'A'*6]
    batches = token_batches(sequences, 50)
    assert sorted(i for b in batches for i in b) == [0, 1, 2, 3]
    assert all(max(len(sequences[i])+2 for i in b)*len(b) <= 50 for b in batches)
    with pytest.raises(ValueError, match='no truncation'):
        token_batches(['A'*1023], 2048)
    with pytest.raises(ValueError, match='smaller'):
        token_batches(['A'*20], 10)


def test_embedding_lookup_uses_sequence_hash_not_row_order(tmp_path):
    from retro_gan.models.baseline import load_embedding_features
    from retro_gan.evaluation.splits import digest
    path = tmp_path/'features.npz'
    np.savez(path, rt_sha256=np.array([digest('DEF'), digest('ABC')]),
             rt_embeddings=np.array([[2., 3.], [4., 5.]]))
    vectors = load_embedding_features(path, ['ABC', 'DEF'], 'rt')
    np.testing.assert_array_equal(vectors, [[4., 5.], [2., 3.]])
    with pytest.raises(ValueError, match='lack frozen'):
        load_embedding_features(path, ['XYZ'], 'rt')


def test_existing_run_is_not_overwritten(tmp_path):
    from argparse import Namespace
    from retro_gan.models.baseline import run
    (tmp_path/'existing.json').write_text('unchanged')
    with pytest.raises(ValueError, match='nonempty'):
        run(Namespace(output=tmp_path))
    assert (tmp_path/'existing.json').read_text() == 'unchanged'


def test_gpu_uuid_normalization_accepts_only_exact_uuid():
    from retro_gan.models.embeddings import normalize_gpu_uuid
    plain = '12345678-ABCD-1234-abcd-123456789abc'
    expected = 'GPU-12345678-abcd-1234-abcd-123456789abc'
    assert normalize_gpu_uuid(plain) == expected
    assert normalize_gpu_uuid('GPU-'+plain) == expected
    for bad in ['0', 'GPU-1234', 'GPU-0', '', 'MIG-'+plain, plain+'\n']:
        with pytest.raises(ValueError, match='Malformed'):
            normalize_gpu_uuid(bad)

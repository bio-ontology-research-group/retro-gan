import json
from pathlib import Path
import tempfile
import unittest

from retro_gan.evaluation.likelihood_comparison import (aligned_scores, compare_runs, compare_scores,
    file_sha, load_run, paired_group_interval)


class LikelihoodComparisonTests(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'data/test-scratch'
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=root)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.expected = {str(i): {'pair_id': str(i), 'evaluation_group': 'group' + str(i),
                                'rna_sequence': 'ACGU', 'labels': [3, 4, 5, 1], 'rna_family': 'family',
                                'split': 'test', 'shuffled_input_ids': [1] if i == 0 else None} for i in range(2)}

    def scores(self, nll=4.0, condition='protein'):
        return [{'pair_id': key, 'evaluation_group': row['evaluation_group'], 'rna_family': 'family',
                 'condition': condition, 'nll': nll, 'nll_per_nt': nll / 4, 'nll_per_token': nll / 4}
                for key, row in self.expected.items()]

    def write(self, path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def test_pair_alignment_is_order_independent_but_rejects_missing_or_duplicate_IDs(self):
        path = self.root / 'scores.jsonl'
        rows = self.scores()
        self.write(path, list(reversed(rows)))
        self.assertEqual(set(aligned_scores(path, self.expected, 'protein')), set(self.expected))
        for invalid in (rows[:1], rows + rows[:1]):
            self.write(path, invalid)
            with self.assertRaises(ValueError): aligned_scores(path, self.expected, 'protein')

    def test_group_condition_and_nucleotide_normalization_must_match(self):
        path = self.root / 'scores.jsonl'
        for field, value in [('evaluation_group', 'wrong'), ('condition', 'family'), ('nll_per_nt', 9.0)]:
            rows = self.scores()
            rows[0][field] = value
            self.write(path, rows)
            with self.assertRaises(ValueError): aligned_scores(path, self.expected, 'protein')

    def test_paired_comparison_cannot_silently_intersect_incomplete_controls(self):
        first = {row['pair_id']: row for row in self.scores(2.0)}
        second = {row['pair_id']: row for row in self.scores(4.0)}
        self.assertEqual(compare_scores(first, second)['mean_difference'], .5)
        second.pop('1')
        with self.assertRaises(ValueError): compare_scores(first, second)
        self.assertEqual(compare_scores(first, second, subset=True)['n_pairs'], 1)
        second['0']['evaluation_group'] = 'wrong'
        with self.assertRaises(ValueError): compare_scores(first, second, subset=True)

    def test_bootstrap_counts_groups_not_rows_and_uses_prespecified_seed(self):
        result = paired_group_interval([.5] * 12, ['g' + str(i // 2) for i in range(12)])
        self.assertEqual(result['n_evaluation_groups'], 6)
        self.assertEqual(result['group_bootstrap_95pct'], [.5, .5])
        self.assertEqual(result['bootstrap_seed'], 17)
        self.assertEqual(result['bootstrap_replicates'], 1000)

    def test_full_saved_run_comparison_checks_manifest_and_training_seed(self):
        prepared = self.root / 'prepared'; prepared.mkdir()
        self.write(prepared / 'tokens.jsonl', list(self.expected.values()))
        manifest = {'pairs_sha256': 'pairs', 'split_sha256': 'split',
                    'tokens_sha256': file_sha(prepared / 'tokens.jsonl'), 'checkpoint_provenance_sha256': 'checkpoint'}
        (prepared / 'manifest.json').write_text(json.dumps(manifest))
        root = self.root / 'runs'; root.mkdir()
        for name, condition, nll in [('pretrained', 'protein', 4.), ('protein-seed17', 'protein', 2.),
                                     ('null-seed17', 'null', 3.), ('family-seed17', 'family', 1.)]:
            directory = root / name; directory.mkdir()
            self.write(directory / 'likelihoods.jsonl', self.scores(nll, condition))
            metrics = {'task': 'conditional_RNA_region_likelihood', 'split': 'test', 'condition': condition,
                       'prepared_manifest': manifest, 'adapter': None if name == 'pretrained' else 'adapter',
                       'adapter_training_condition': condition, 'adapter_training_seed': 17,
                       'metrics': {'n_pairs': 2, 'nll_per_nt': nll / 4}}
            (directory / 'metrics.json').write_text(json.dumps(metrics))
        self.write(root / 'protein-seed17/shuffled_likelihoods.jsonl', self.scores(3., 'shuffled')[:1])
        result = compare_runs(root, prepared, seeds=[17])
        self.assertFalse(result['model_selection_performed'])
        self.assertEqual(result['report_status'], 'interim_incomplete_seed_panel')
        self.assertEqual(result['pending_seeds'], [23, 41])
        self.assertEqual(result['primary_comparisons']['versus_null']['mean_difference'], .25)
        self.assertEqual(result['primary_comparisons']['versus_family_oracle']['mean_difference'], -.25)
        directory = root / 'protein-seed17'
        metrics = json.loads((directory / 'metrics.json').read_text())
        metrics['adapter_training_seed'] = 23
        (directory / 'metrics.json').write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, 'seed'): load_run(directory, 'protein', 17, manifest, self.expected)
        metrics['adapter_training_seed'] = 17
        metrics['prepared_manifest']['tokens_sha256'] = 'different'
        (directory / 'metrics.json').write_text(json.dumps(metrics))
        with self.assertRaisesRegex(ValueError, 'manifest'): load_run(directory, 'protein', 17, manifest, self.expected)


if __name__ == '__main__':
    unittest.main()

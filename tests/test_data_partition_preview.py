import unittest

from retro_gan.data.partition_preview import propose
from retro_gan.data.schema import sequence_hash


class PartitionPreviewTests(unittest.TestCase):
    def rows(self):
        rows = []
        for i in range(12):
            protein = 'M' + 'ACDEFGHIKLNP'[i]
            rna = 'ACGU' + 'ACGU'[i // 4] + 'ACGU'[i % 4]
            rows.append({'pair_id': str(i), 'rt_sequence': protein, 'rna_sequence': rna,
                         'rt_sha256': sequence_hash(protein), 'rna_sha256': sequence_hash(rna),
                         'rt_cluster': 'rt' + str(i), 'rna_cluster': 'rna' + str(i),
                         'locus_cluster': 'genome' + str(i), 'evaluation_group': 'group' + str(i),
                         'rna_family': 'family' + str(i // 6), 'benchmark_role': 'primary_candidate',
                         'source_overlap_audit': {'touches_prior_development': i == 0, 'touches_reserved_external': False}})
        return rows

    def test_family_coverage_and_development_train_only_without_freezing(self):
        rows, excluded, assignments, report = propose(self.rows(), token_exclusions={})
        self.assertEqual(report['status'], 'proposed_not_frozen')
        self.assertEqual(assignments['0']['split'], 'train')
        self.assertFalse(excluded)
        self.assertTrue(all(c.get('achieved') for c in report['family_coverage_constraints']))
        self.assertTrue(all(report['splits'][label]['unique_model_pairs'] > 0 for label in ('train', 'validation', 'test')))
        self.assertEqual(assignments, propose(list(reversed(self.rows())), token_exclusions={})[2])

    def test_external_and_common_model_coverage_excluded_before_partition(self):
        records = self.rows()
        records[1]['source_overlap_audit']['touches_reserved_external'] = True
        records[2]['rt_sequence'] = 'M' * 1023
        rows, excluded, assignments, report = propose(records, token_exclusions={'3': 'RNA_token_limit'})
        self.assertEqual(len(excluded), 3)
        self.assertFalse({'1', '2', '3'} & set(assignments))
        self.assertEqual(report['primary_lengths']['RT_over_1022'], 1)

    def test_model_pair_weights_ignore_repeated_loci(self):
        records = self.rows()
        records.append({**records[0], 'pair_id': 'duplicate'})
        rows, excluded, assignments, report = propose(records)
        self.assertEqual(assignments['duplicate']['split'], 'train')
        self.assertEqual(sum(s['unique_model_pairs'] for s in report['splits'].values()), 12)
        self.assertEqual(sum(s['locus_rows'] for s in report['splits'].values()), 13)
        self.assertFalse(report['tokenizer_audit_supplied'])


if __name__ == '__main__':
    unittest.main()

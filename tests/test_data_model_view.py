import unittest

from retro_gan.data.model_view import deduplicate
from retro_gan.data.schema import sequence_hash


class ModelViewTests(unittest.TestCase):
    def rows(self):
        base = {'schema_version': 1, 'pair_id': 'one', 'source_release': 'source', 'source_record_id': 'one',
                'source_url': 'https://example.org/source', 'evidence_type': 'genomic_association',
                'pairing_evidence': 'native association', 'protein_scope': 'predicted_complete_cds',
                'full_length_known': False, 'rna_scope': 'cm_matched_region',
                'alternative_partner_status': 'unmeasured', 'provenance': [{'sha256': 'sourcehash'}],
                'rt_sequence': 'MKA', 'rna_sequence': 'ACGU', 'rt_sha256': sequence_hash('MKA'),
                'rna_sha256': sequence_hash('ACGU'), 'rt_cluster': 'rt_group', 'rna_cluster': 'rna_group',
                'locus_cluster': 'genome_one', 'evaluation_group': 'group', 'rna_family': 'family_one',
                'rt_family_id': 'rt_family', 'assay_endpoint': None, 'measurement': None}
        return [base, {**base, 'pair_id': 'two', 'source_record_id': 'two', 'locus_cluster': 'genome_two', 'rna_family': 'family_two'}]

    def test_dedup_retains_support_and_family_ambiguity_without_weighting(self):
        rows = deduplicate(self.rows(), {'one': 'train', 'two': 'train'})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['model_weight'], 1.0)
        self.assertEqual(rows[0]['source_pair_ids'], ['one', 'two'])
        self.assertEqual(rows[0]['source_locus_clusters'], ['genome_one', 'genome_two'])
        self.assertEqual(rows[0]['locus_cluster'], 'group')
        self.assertEqual(rows[0]['evaluation_group'], 'group')
        self.assertIsNone(rows[0]['rna_family'])
        self.assertEqual(rows[0]['rna_family_candidates'], ['family_one', 'family_two'])
        self.assertEqual(len(rows[0]['source_support']), 2)

    def test_cross_partition_duplicates_and_wrong_group_metadata_fail(self):
        with self.assertRaises(ValueError):
            deduplicate(self.rows(), {'one': 'train', 'two': 'test'})
        with self.assertRaises(ValueError):
            deduplicate(self.rows(), {'one': {'split': 'train', 'evaluation_group': 'wrong'}, 'two': 'train'})
        rows = self.rows()
        rows[1]['evaluation_group'] = 'other'
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            deduplicate(rows, {'one': 'train', 'two': 'train'})


if __name__ == '__main__':
    unittest.main()

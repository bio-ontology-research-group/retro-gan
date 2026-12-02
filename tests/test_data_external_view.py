import unittest

from retro_gan.data.buffington import import_rows
from retro_gan.data.external_view import partition_external


class ExternalViewTests(unittest.TestCase):
    def rows(self):
        source = {'I.D.': 'NRT-1', 'Accession Number': 'locus', 'Organism': 'organism', 'Retron I.D.': 'one',
                  'Reverse Transcriptase (RT) sequence': 'MKA', 'Putative native msr-msd': 'ACGU',
                  'msr-msd with a 81nt RFP repair template': 'ACGUACGU'}
        row = import_rows([source], [])[0][0]
        row.update(evaluation_group='first', source_overlap_audit={'touches_prior_development': False})
        other = {**row, 'pair_id': 'prior_overlap', 'evaluation_group': 'second',
                 'source_overlap_audit': {'touches_prior_development': True}}
        return [row, other]

    def test_independent_and_prior_overlap_never_become_training(self):
        rows = self.rows()
        groups = [{'pair_ids': [r['pair_id']]} for r in rows]
        clean, diagnostic = partition_external(rows, groups, {'main_source'})
        self.assertEqual((len(clean), len(diagnostic)), (1, 1))
        self.assertFalse(clean[0]['eligible_for_main_model_training'])
        self.assertIsNone(clean[0]['split'])
        self.assertEqual(diagnostic[0]['evaluation_partition'], 'prior_development_overlap_diagnostic')

    def test_frozen_primary_overlap_rejected(self):
        rows = self.rows()
        groups = [{'pair_ids': [rows[0]['pair_id'], 'main_source']}, {'pair_ids': [rows[1]['pair_id']]}]
        with self.assertRaisesRegex(ValueError, 'overlaps frozen'):
            partition_external(rows, groups, {'main_source'})


if __name__ == '__main__':
    unittest.main()

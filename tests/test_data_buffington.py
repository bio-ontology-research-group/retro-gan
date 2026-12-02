import unittest

from retro_gan.data.buffington import import_rows


class BuffingtonTests(unittest.TestCase):
    def row(self):
        return {'I.D.': 'NRT-1', 'Accession Number': 'locus-1', 'Organism': 'organism',
                'Retron I.D.': 'Retron-one', 'Reverse Transcriptase (RT) sequence': 'MKAA',
                'Putative native msr-msd': 'acgtacgt',
                'msr-msd with a 81nt RFP repair template (sequence)': 'ccccacgt'}

    def test_native_and_engineered_sequences_never_share_endpoint_labels(self):
        native, engineered, excluded = import_rows([self.row(), {'I.D.': ''}], [])
        self.assertEqual(len(native), 1)
        self.assertEqual(len(engineered), 1)
        self.assertEqual(len(excluded), 1)
        self.assertEqual(native[0]['rna_sequence'], 'ACGUACGU')
        self.assertEqual(engineered[0]['rna_sequence'], 'CCCCACGU')
        self.assertEqual(native[0]['benchmark_role'], 'reserved_external_source')
        self.assertFalse(native[0]['full_length_known'])
        self.assertEqual(native[0]['rna_scope'], 'putative_native_msr_msd')
        self.assertEqual(engineered[0]['evidence_type'], 'candidate_locus')
        self.assertIsNone(engineered[0]['measurement'])
        self.assertNotEqual(native[0]['pair_id'], engineered[0]['pair_id'])

    def test_source_duplicates_and_missing_partner_fail(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            import_rows([self.row(), self.row()], [])
        row = self.row()
        row['Putative native msr-msd'] = ''
        with self.assertRaisesRegex(ValueError, 'lacks'):
            import_rows([row], [])


if __name__ == '__main__':
    unittest.main()

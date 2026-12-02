import copy
import unittest

from retro_gan.data.candidate_pairs import audit_pairs, overlapping_regions


class CandidatePairTests(unittest.TestCase):
    def fixture(self):
        locus = {'gene_uid': 'g1', 'genome_id': 'genome', 'contig_id': 'contig',
                 'fam_id': 'RT_cluster_unrelated_to_RNA_label', 'start_bp': 200, 'end_bp': 211,
                 'strand': '+', 'protein_sequence_from_cds': 'MKA', 'translation_flags': [],
                 'context_start_1based': 1, 'context_end_1based_inclusive': 400,
                 'context_reverse_complemented': False,
                 'context_dna_rt_oriented': 'A' * 99 + 'ACGTACGTAC' + 'A' * 291}
        hit = {'target_id': 't1', 'gene_uid': 'g1', 'genome_id': 'genome', 'contig_id': 'contig',
               'rna_genomic_start_1based': 100, 'rna_genomic_end_1based_inclusive': 109,
               'rna_genomic_strand': '+', 'rna_segment_sequence': 'ACGUACGUAC',
               'cm_query_name': 'RNA_family', 'model_from': 1, 'model_to': 10, 'evalue': 1e-9,
               'bit_score': 30.0, 'hit_id': 'h1', 'infernal_included': True,
               'same_strand_as_candidate_rt': True, 'overlaps_candidate_rt_cds': False, 'truncation': 'no'}
        rt = {'full_sequence_score': '200', 'full_sequence_evalue': '1e-40'}
        return {'t1': locus}, [hit], {'t1': rt}, {'RNA_family': 10}, []

    def test_strict_is_only_inferred_association_with_region_scope(self):
        rows, summary = audit_pairs(*self.fixture())
        self.assertEqual(summary['n_strict_pairs'], 1)
        row = rows[0]
        self.assertEqual(row['evidence_type'], 'genomic_association')
        self.assertEqual(row['rna_family'], 'RNA_family')
        self.assertEqual(row['protein_scope'], 'predicted_complete_cds')
        self.assertFalse(row['full_length_known'])
        self.assertFalse(row['nearby_rt_inventory_complete'])
        self.assertEqual(row['rna_scope'], 'cm_matched_region')
        self.assertIsNone(row['binding_label'])

    def test_all_reported_candidates_retained_after_quality_filters(self):
        values = self.fixture()
        values[0]['t1']['translation_flags'] = ['contig_edge_partial_start_unknown']
        values[1][0]['evalue'] = .005
        rows, summary = audit_pairs(*values)
        self.assertEqual(len(rows), 1)
        self.assertEqual(summary['n_strict_pairs'], 0)
        self.assertEqual(rows[0]['evidence_type'], 'candidate_locus')
        self.assertIn('predicted_CDS_QC', rows[0]['strict_exclusion_reasons'])
        self.assertIn('RNA_significance_or_model_coverage', rows[0]['strict_exclusion_reasons'])

    def test_exact_locus_dedup_preserves_conflicting_model_labels(self):
        values = self.fixture()
        second = {**values[1][0], 'cm_query_name': 'other', 'hit_id': 'h2'}
        values[1].append(second)
        values[3]['other'] = 10
        rows, summary = audit_pairs(*values)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(rows[0]['supporting_hits']), 2)
        self.assertIsNone(rows[0]['rna_family'])
        self.assertEqual(summary['n_strict_pairs'], 0)

    def test_multiple_nonoverlapping_regions_remain_multiple_candidates(self):
        values = self.fixture()
        values[1].append({**values[1][0], 'hit_id': 'h2', 'rna_genomic_start_1based': 120,
                          'rna_genomic_end_1based_inclusive': 129, 'rna_segment_sequence': 'AAAAAAAAAA'})
        rows, summary = audit_pairs(*values)
        self.assertEqual(len(rows), 2)
        self.assertEqual(summary['n_strict_pairs'], 0)
        self.assertTrue(all(len(row['plausible_RNA_region_groups']) == 2 for row in rows))

    def test_overlapping_boundaries_are_grouped_but_not_merged_into_new_sequence(self):
        values = self.fixture()
        values[1].append({**values[1][0], 'hit_id': 'h2', 'rna_genomic_start_1based': 101,
                          'rna_genomic_end_1based_inclusive': 110, 'rna_segment_sequence': 'CGUACGUACA'})
        rows, summary = audit_pairs(*values)
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r['rna_overlap_group'] for r in rows}), 1)
        self.assertEqual(summary['n_strict_pairs'], 0)
        self.assertTrue(all('RNA_boundaries_ambiguous' in r['strict_exclusion_reasons'] for r in rows))
        self.assertTrue(all(len(r['rna_sequence']) == 10 for r in rows))

    def test_neighbor_RT_ambiguity_and_conflicting_exact_sequences(self):
        values = self.fixture()
        values[0]['t2'] = {**values[0]['t1'], 'gene_uid': 'g2', 'start_bp': 300, 'end_bp': 311}
        values[2]['t2'] = values[2]['t1']
        rows, summary = audit_pairs(*values)
        self.assertEqual(summary['n_strict_pairs'], 0)
        self.assertEqual(rows[0]['observed_nearby_rt_gene_uids'], ['g1', 'g2'])
        values[1].append({**values[1][0], 'rna_segment_sequence': 'CCCCCCCCCC'})
        with self.assertRaisesRegex(ValueError, 'conflicting sequences'):
            audit_pairs(*values)

    def test_oriented_context_is_independent_sequence_and_geometry_check(self):
        values = self.fixture()
        values[1][0]['rna_segment_sequence'] = 'CCCCCCCCCC'
        with self.assertRaisesRegex(ValueError, 'oriented genomic context'):
            audit_pairs(*values)
        values = self.fixture()
        values[1][0]['same_strand_as_candidate_rt'] = False
        with self.assertRaisesRegex(ValueError, 'geometry'):
            audit_pairs(*values)


if __name__ == '__main__':
    unittest.main()

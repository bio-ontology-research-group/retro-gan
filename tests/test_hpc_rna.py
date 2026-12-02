import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/hpc'))
spec = importlib.util.spec_from_file_location('annotate_retron_rna', ROOT / 'scripts/hpc/annotate_retron_rna.py')
rna = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rna)


class RNAAnnotationTests(unittest.TestCase):
    def setUp(self):
        scratch = ROOT / 'data/test-scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.work = Path(self.temp.name)

    def locus(self, reverse=False, gene='g1'):
        genomic = 'AACCGGTTAACCGGTTAACC'
        return {'status': 'recovered', 'gene_uid': gene, 'genome_id': 'genome',
                'contig_id': 'contig', 'fam_id': 'family', 'start_bp': 108, 'end_bp': 113,
                'strand': '-' if reverse else '+', 'context_start_1based': 101,
                'context_end_1based_inclusive': 120, 'context_reverse_complemented': reverse,
                'context_dna_rt_oriented': rna.reverse_complement(genomic) if reverse else genomic,
                'protein_sequence_from_cds': 'MK'}

    def table(self, target='locus_000001', model='model0', start=3, end=7, strand='+', inc='!', evalue='1e-6', trunc='no'):
        return f'{target} - {model} - cm 1 5 {start} {end} {strand} {trunc} 1 0.50 0.0 30.0 {evalue} {inc} hit description retained\n'

    def parse(self, text, mapping=None):
        path = self.work / 'hits.tbl'
        path.write_text(text)
        return rna.parse_tblout(path, mapping or {'locus_000001': self.locus()})

    def prepare(self):
        models = self.work / 'reference/cm'
        models.mkdir(parents=True)
        files = []
        for i in range(21):
            raw = f'INFERNAL1/a\nNAME model{i}\nALPH RNA\nECMLC x\nECMGC x\nECMLI x\nECMGI x\n//\nHMMER3/f\nNAME shared_filter_hmm_name\nALPH RNA\n//\n'.encode()
            path = models / f'model{i}.cm'
            path.write_bytes(raw)
            files.append({'path': 'cm/' + path.name, 'sha256': hashlib.sha256(raw).hexdigest(), 'url': 'https://example.org/' + path.name})
        (models.parent / 'manifest.json').write_text(json.dumps({'files': files, 'repository': 'fixture', 'commit': 'fixture'}))
        loci = self.work / 'loci.jsonl'
        loci.write_text(json.dumps(self.locus()) + '\n')
        return loci, models

    def test_four_coordinate_orientation_combinations(self):
        genomic = 'AACCGGTTAACCGGTTAACC'
        for reverse in (False, True):
            for strand in ('+', '-'):
                with self.subTest(reverse=reverse, strand=strand):
                    start, end = (3, 7) if strand == '+' else (7, 3)
                    hit = rna.genomic_region(self.locus(reverse), start, end, strand)
                    expected_coords = (114, 118) if reverse else (103, 107)
                    self.assertEqual((hit['rna_genomic_start_1based'], hit['rna_genomic_end_1based_inclusive']), expected_coords)
                    expected_strand = '-' if (strand == '-') != reverse else '+'
                    expected = genomic[expected_coords[0]-101:expected_coords[1]-100]
                    if expected_strand == '-':
                        expected = rna.reverse_complement(expected)
                    self.assertEqual(hit['rna_genomic_strand'], expected_strand)
                    self.assertEqual(hit['rna_segment_sequence'], expected.replace('T', 'U'))

    def test_keeps_questionable_and_truncated_hits_without_positive_labels(self):
        rows = self.parse(self.table() + self.table(inc='?', evalue='0.5', trunc="5'"))
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[0]['infernal_included'])
        self.assertFalse(rows[1]['infernal_included'])
        self.assertEqual(rows[1]['truncation'], "5'")
        self.assertEqual(rows[1]['description'], 'hit description retained')
        self.assertTrue(all(not row['training_positive_eligible'] and row['binding_label'] is None for row in rows))
        self.assertTrue(all(row['rna_scope'] == 'cm_matched_region' for row in rows))

    def test_rejects_invalid_scores_markers_targets_and_coordinates(self):
        invalid = [self.table(evalue='nan'), self.table(evalue='-1'), self.table(inc='X'),
                   self.table(target='unknown'), self.table(start=0), self.table(end=21),
                   self.table(start=7, end=3), 'malformed\n']
        for table in invalid:
            with self.subTest(table=table), self.assertRaises(ValueError):
                self.parse(table)

    def test_context_duplicates_and_multiple_nearby_RTs_are_ambiguous(self):
        mapping = {'locus_000001': self.locus(), 'locus_000002': self.locus(gene='g2')}
        rows = self.parse(self.table() + self.table(target='locus_000002'), mapping)
        rna.annotate_ambiguity(rows, mapping)
        self.assertTrue(all(row['multiple_pilot_rt_neighbors'] for row in rows))
        self.assertTrue(all(row['overlapping_context_ambiguity'] for row in rows))
        self.assertEqual(rows[0]['same_region_other_contexts'], ['locus_000002'])
        self.assertFalse(rows[0]['nearby_rt_inventory_complete'])
        self.assertFalse(rows[0]['training_positive_eligible'])

    def test_preparation_and_parse_verify_inputs_and_preserve_source_identity(self):
        loci, models = self.prepare()
        output = self.work / 'out'
        prepared = rna.prepare_inputs(loci, models, output)
        self.assertEqual(prepared['n_models'], 21)
        table = self.work / 'external.tbl'
        table.write_text(self.table())
        summary = rna.publish_hits(output, table)
        self.assertFalse(summary['search_execution_verified_by_this_process'])
        row = json.loads((output / 'rna_region_hits.jsonl').read_text())
        self.assertEqual(row['provenance']['cm_sha256'], prepared['models']['model0']['sha256'])
        self.assertEqual(row['provenance']['loci_input_sha256'], rna.checksum(loci))
        (output / 'contexts.fna').write_text('changed context\n')
        with self.assertRaisesRegex(ValueError, 'prepared input changed'):
            rna.publish_hits(output, table)

    def test_prepare_rejects_missing_models_empty_contexts_and_changed_sources(self):
        loci, models = self.prepare()
        (models / 'model0.cm').write_text('changed source')
        with self.assertRaisesRegex(ValueError, 'differs from source manifest'):
            rna.prepare_inputs(loci, models, self.work / 'out')
        empty_models = self.work / 'empty'
        empty_models.mkdir()
        with self.assertRaisesRegex(ValueError, 'exactly 21'):
            rna.prepare_inputs(loci, empty_models, self.work / 'out')
        loci.write_text('')
        with self.assertRaisesRegex(ValueError, 'no recovered contexts'):
            rna.prepare_inputs(loci, models, self.work / 'out')

    def test_run_uses_common_database_fixed_defaults_and_no_shell(self):
        loci, models = self.prepare()
        output = self.work / 'out'
        executable = self.work / 'cmsearch'
        executable.write_text('fixture executable, never invoked')

        def simulated_run(command, **kwargs):
            self.assertNotIn('shell', kwargs)
            self.assertTrue(kwargs['check'])
            for flag, value in [('-Z', '10.0'), ('--FZ', '500.0'), ('-E', '10'), ('--incE', '0.01')]:
                self.assertEqual(command[command.index(flag)+1], value)
            self.assertEqual(command[-1], str(output / 'contexts.fna'))
            Path(command[command.index('--tblout')+1]).write_text(self.table())

        with patch.object(rna.subprocess, 'run', side_effect=simulated_run), contextlib.redirect_stdout(io.StringIO()):
            rna.main(['--loci', str(loci), '--models', str(models), '--cmsearch', str(executable), '--output', str(output)])
        summary = json.loads((output / 'summary.json').read_text())
        self.assertEqual(summary['n_reported_hits'], 1)
        self.assertTrue(summary['search_execution_verified_by_this_process'])
        self.assertEqual(summary['run_metadata']['inclusion_evalue'], 0.01)

    def test_auto_search_space_counts_both_strands_and_retains_PADLOC_floor(self):
        small = rna.search_space_metadata(1_926_739, 'auto')
        self.assertEqual(small['statistical_search_space_mb'], 10.0)
        self.assertEqual(small['actual_target_bases'], 1_926_739)
        self.assertEqual(small['searched_strand_factor'], 2)
        self.assertEqual(small['effective_target_bases'], 3_853_478)
        large = rna.search_space_metadata(100_000_000, 'auto')
        self.assertEqual(large['statistical_search_space_mb'], 200.0)
        self.assertEqual(large['effective_target_mb'], 200.0)
        boundary = rna.search_space_metadata(5_000_001, 'auto')
        self.assertEqual(boundary['statistical_search_space_mb'], 10.000002)

    def test_explicit_search_space_never_understates_pooled_database(self):
        pilot = rna.search_space_metadata(1_926_739, '10')
        self.assertEqual(pilot['statistical_search_space_mb'], 10.0)
        self.assertEqual(rna.search_space_metadata(100_000_000, '200')['statistical_search_space_mb'], 200.0)
        for invalid in ('10', 'nan', 'inf', '-10', 'nonsense'):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                rna.search_space_metadata(100_000_000, invalid)

    def test_prepare_records_auto_search_space(self):
        loci, models = self.prepare()
        prepared = rna.prepare_inputs(loci, models, self.work / 'out', 'auto')
        self.assertEqual(prepared['search_space']['requested_z_mb'], 'auto')
        self.assertEqual(prepared['search_space']['actual_target_bases'], 20)
        self.assertEqual(prepared['search_space']['statistical_search_space_mb'], 10.0)


if __name__ == '__main__':
    unittest.main()

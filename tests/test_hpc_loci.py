import importlib.util
from pathlib import Path
import unittest
import json
import tempfile
import gzip
import io
import tarfile
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/hpc/recover_rt_loci.py'
spec = importlib.util.spec_from_file_location('recover_rt_loci', SCRIPT)
loci = importlib.util.module_from_spec(spec); spec.loader.exec_module(loci)


class LocusRecoveryTests(unittest.TestCase):
    def row(self, start=4, end=12, strand='+'):
        return {'gene_uid':'g1','genome_id':'genome','contig_id':'c','start_bp':start,
                'end_bp':end,'strand':strand,'is_contig_edge':0}

    def test_exact_forward_cds_not_inferred_rna(self):
        result=loci.extract_locus(self.row(), {'c':'CCCATGAAATAAGGG'}, 2)
        self.assertEqual(result['cds_dna'],'ATGAAATAA')
        self.assertEqual(result['protein_sequence_from_cds'],'MK')
        self.assertEqual(result['context_dna_rt_oriented'],'CCATGAAATAAGG')
        self.assertEqual((result['context_start_1based'],result['context_end_1based_inclusive']),(2,14))
        self.assertIsNone(result['rna_sequence']);self.assertIsNone(result['binding_label'])

    def test_reverse_strand_recovers_coding_direction(self):
        contig='CCC'+loci.reverse_complement('ATGAAATAA')+'GGG'
        result=loci.extract_locus(self.row(strand='-'),{'c':contig},2)
        self.assertEqual(result['cds_dna'],'ATGAAATAA')
        self.assertEqual(result['protein_sequence_from_cds'],'MK')
        self.assertTrue(result['context_reverse_complemented'])

    def test_out_of_range_is_not_silently_truncated(self):
        result=loci.extract_locus(self.row(end=30),{'c':'ATGAAATAA'},2)
        self.assertEqual(result['status'],'invalid_coordinates')

    def test_context_truncation_explicit(self):
        result=loci.extract_locus(self.row(start=1,end=9),{'c':'ATGAAATAA'},2000)
        self.assertTrue(result['context_left_truncated']);self.assertTrue(result['context_right_truncated'])

    def test_internal_stop_is_flagged(self):
        result=loci.extract_locus(self.row(start=1,end=12),{'c':'ATGTAAAAATAA'},0)
        self.assertIn('internal_stop',result['translation_flags'])

    def test_partial_does_not_fabricate_initiator(self):
        self.assertEqual(loci.translate_cds('GTGAAATAA'), 'MK')
        self.assertEqual(loci.translate_cds('GTGAAATAA',partial_start=True), 'VK')

    def test_iupac_complement(self):
        self.assertEqual(loci.reverse_complement('ARYKMBVDHSWN'), 'NWSDHBVKMRYT')

    def test_translation_length_mismatch_flagged(self):
        row=self.row();row['aa_len']=99
        result=loci.extract_locus(row,{'c':'CCCATGAAATAAGGG'},2)
        self.assertIn('translation_length_mismatch_index',result['translation_flags'])

    def test_duplicate_contigs_rejected(self):
        with self.assertRaises(ValueError):loci.parse_fasta('>a\nACGT\n>a\nACGT\n')

    def test_export_members_preserves_all_rows_and_refuses_wrong_scope(self):
        scratch = SCRIPT.parents[2] / 'data' / 'test-tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            members = root / 'members'; members.mkdir()
            (members / 'summary.json').write_text(json.dumps({'shards':[{'n_loci':2}]}))
            (members / 'spire_s0_rt_members.parquet').write_bytes(b'fixture')
            rows = [dict(self.row(), gene_uid=uid, source_db='spire_v1', fam_id='f1') for uid in ('g1','g2')]
            args = SimpleNamespace(members=members, duckdb='unused', cpus=1, expected_count=2, output=root/'out')
            with patch.object(loci, 'run_sql', return_value=rows):
                loci.export_members(args)
            self.assertEqual([json.loads(line) for line in (args.output/'all_loci.jsonl').read_text().splitlines()], rows)
            self.assertEqual(json.loads((args.output/'summary.json').read_text())['n_loci'], 2)
            args.output=root/'wrong'; args.expected_count=3
            with patch.object(loci, 'run_sql', return_value=rows), self.assertRaises(ValueError):
                loci.export_members(args)
            self.assertFalse(args.output.exists())
            args.expected_count=2
            with patch.object(loci, 'run_sql', return_value=[rows[0],rows[0]]), self.assertRaises(ValueError):
                loci.export_members(args)

    def test_completed_genome_is_visible_before_next_genome_failure(self):
        scratch = SCRIPT.parents[2] / 'data' / 'test-tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root = Path(tmp)
            rows = [dict(self.row(), gene_uid=genome, genome_id=genome, source_db='spire_v1')
                    for genome in ('first','broken')]
            inputs = root/'loci.jsonl'
            inputs.write_text(''.join(json.dumps(row)+'\n' for row in rows))
            archive = root/'genomes.tar'
            with tarfile.open(archive, 'w') as handle:
                for genome, content in [('first',gzip.compress(b'>c\nCCCATGAAATAAGGG\n')),('broken',b'invalid gzip')]:
                    info=tarfile.TarInfo(genome+'.fa.gz');info.size=len(content)
                    handle.addfile(info,io.BytesIO(content))
            args=SimpleNamespace(loci=inputs,spire_tar=archive,flank=2,output=root/'out')
            original=loci.gzip.decompress
            def fail_after_checking_visible_output(raw):
                if raw==b'invalid gzip':
                    # This read occurs while the extraction writer is still
                    # open: context-manager cleanup has not flushed it for us.
                    records=[json.loads(line) for line in (args.output/'candidate_loci.jsonl').read_text().splitlines()]
                    self.assertEqual(len(records),1)
                    self.assertEqual(records[0]['status'],'recovered')
                    self.assertEqual(records[0]['gene_uid'],'first')
                    raise ValueError('simulated corrupt second genome')
                return original(raw)
            with patch.object(loci.gzip,'decompress',side_effect=fail_after_checking_visible_output), self.assertRaises(ValueError):
                loci.extract(args)
            self.assertFalse((args.output/'summary.json').exists())

    def test_missing_genomes_count_as_explicit_output_records(self):
        scratch = SCRIPT.parents[2] / 'data' / 'test-tmp'
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            root=Path(tmp)
            row=dict(self.row(),source_db='spire_v1')
            inputs=root/'loci.jsonl';inputs.write_text(json.dumps(row)+'\n')
            archive=root/'empty.tar'
            with tarfile.open(archive,'w'):
                pass
            args=SimpleNamespace(loci=inputs,spire_tar=archive,flank=2,output=root/'out')
            loci.extract(args)
            summary=json.loads((args.output/'summary.json').read_text())
            records=[json.loads(line) for line in (args.output/'candidate_loci.jsonl').read_text().splitlines()]
            self.assertEqual(summary['n_output_loci'],len(records))
            self.assertEqual(summary['n_output_loci'],1)
            self.assertEqual(summary['output_status_counts'],{'genome_missing_in_archive':1})
            self.assertEqual(records[0]['status'],'genome_missing_in_archive')
            self.assertIsNone(records[0]['binding_label'])


if __name__=='__main__':unittest.main()

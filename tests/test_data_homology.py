from pathlib import Path
import tempfile
import unittest

from retro_gan.data.homology import POLICY, alignment_command, qualifying_edges, sequence_clusters


class HomologyTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / 'data/test-scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'alignments.tsv'

    def write(self, lengths, extra):
        lines = ''.join(f'{key}\t{key}\t1\t1\t1\t{length}\t{length}\n' for key, length in lengths.items()) + extra
        expanded = []
        for line in lines.splitlines():
            fields = line.split('\t')
            qend = round(float(fields[3]) * int(fields[5]))
            tend = round(float(fields[4]) * int(fields[6]))
            expanded.append(line + f'\t1\t{qend}\t1\t{tend}\n')
        self.path.write_text(''.join(expanded))

    def test_transitive_edges_do_not_leave_representative_only_leakage(self):
        lengths = {'a': 100, 'b': 100, 'c': 100, 'd': 100}
        self.write(lengths, 'a\tb\t0.75\t0.9\t0.9\t100\t100\nb\tc\t0.71\t0.9\t0.9\t100\t100\n')
        edges, _ = qualifying_edges(self.path, lengths, 'rt', POLICY)
        clusters = sequence_clusters(lengths, edges, 'test')
        self.assertEqual(clusters['a'], clusters['c'])
        self.assertNotEqual(clusters['a'], clusters['d'])
        near, _ = qualifying_edges(self.path, lengths, 'rt', POLICY, near_duplicate=True)
        self.assertEqual(near, [])

    def test_containment_blocks_full_precursor_fragment_leakage(self):
        lengths = {'short': 100, 'long': 300}
        self.write(lengths, 'short\tlong\t0.95\t0.95\t0.317\t100\t300\n')
        edges, contained = qualifying_edges(self.path, lengths, 'rna', POLICY)
        self.assertEqual(edges, [('long', 'short')])
        self.assertEqual(contained, 1)
        without, _ = qualifying_edges(self.path, lengths, 'rna', {**POLICY, 'rna_containment_enabled': False})
        self.assertFalse(without)
        self.write(lengths, 'short\tlong\t0.95\t0.50\t0.167\t100\t300\n')
        self.assertFalse(qualifying_edges(self.path, lengths, 'rna', POLICY)[0])

    def test_bidirectional_coverage_and_independent_RT_RNA_thresholds(self):
        lengths = {'a': 100, 'b': 100}
        self.write(lengths, 'a\tb\t0.75\t0.85\t0.85\t100\t100\n')
        self.assertTrue(qualifying_edges(self.path, lengths, 'rt', POLICY)[0])
        self.assertFalse(qualifying_edges(self.path, lengths, 'rna', POLICY)[0])
        self.write(lengths, 'a\tb\t0.85\t0.85\t0.75\t100\t100\n')
        self.assertFalse(qualifying_edges(self.path, lengths, 'rt', POLICY)[0])

    def test_incomplete_and_malformed_results_fail_closed(self):
        lengths = {'a': 100, 'b': 100}
        self.path.write_text('a\ta\t1\t1\t1\t100\t100\t1\t100\t1\t100\n')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            qualifying_edges(self.path, lengths, 'rt', POLICY)
        for extra in ('a\tb\tnan\t1\t1\t100\t100\n', 'a\tb\t90\t1\t1\t100\t100\n', 'a\tb\t1\t1\t1\t99\t100\n'):
            self.write(lengths, extra)
            with self.assertRaises(ValueError):
                qualifying_edges(self.path, lengths, 'rt', POLICY)

    def test_alignment_command_requests_all_pairs_and_true_identity(self):
        command = alignment_command('mmseqs', self.path.parent, 'rna', 800, 8)
        for flag, value in [('--prefilter-mode', '2'), ('--max-seqs', '800'),
                            ('--alignment-mode', '3'), ('--strand', '2'), ('-c', '0')]:
            self.assertEqual(command[command.index(flag)+1], value)

    def test_development_fragment_guard_is_separate_from_main_RT_clusters(self):
        lengths = {'domain': 150, 'complete': 400}
        self.write(lengths, 'domain\tcomplete\t0.75\t0.80\t0.30\t150\t400\n')
        self.assertFalse(qualifying_edges(self.path, lengths, 'rt', POLICY)[0])
        guarded, _ = qualifying_edges(self.path, lengths, 'rt', POLICY, source_fragment_ids={'domain'})
        self.assertEqual(guarded, [('complete', 'domain')])
        self.assertFalse(qualifying_edges(self.path, lengths, 'rt', POLICY, source_fragment_ids=set())[0])


if __name__ == '__main__':
    unittest.main()

import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from retro_gan.data.buffington import import_rows
from retro_gan.data.external_view import partition_external
from retro_gan.data.schema import sequence_hash
from retro_gan.models import external_evaluation as external


class ExternalEvaluationTests(unittest.TestCase):
    def setUp(self):
        scratch = Path(__file__).resolve().parents[1] / 'data/test-scratch'
        scratch.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.main, self.audit, self.training, self.ext = [self.root / name for name in ('main', 'audit', 'training', 'external')]
        for path in (self.main, self.audit, self.training, self.ext): path.mkdir()
        source = {'I.D.': 'NRT-1', 'Accession Number': 'locus', 'Organism': 'organism', 'Retron I.D.': 'one',
                  'Reverse Transcriptase (RT) sequence': 'MKA', 'Putative native msr-msd': 'ACGU',
                  'msr-msd with a 81nt RFP repair template': 'ACGUACGU'}
        self.row = import_rows([source], [])[0][0]
        self.row.update(evaluation_group='external_group', source_overlap_audit={'touches_prior_development': False})
        primary = {**self.row, 'pair_id': 'main_source', 'benchmark_role': 'primary_candidate',
                   'rt_sequence': 'MAA', 'rna_sequence': 'GGCC', 'rt_sha256': sequence_hash('MAA'), 'rna_sha256': sequence_hash('GGCC')}
        self.components = [{'pair_ids': [primary['pair_id']]}, {'pair_ids': [self.row['pair_id']]}]
        self.write_rows(self.audit / 'pairs_with_clusters.jsonl', [primary, self.row])
        external.write_json(self.audit / 'cluster_audit.json', {'policy': {}, 'source_overlap_components': self.components})
        model_row = {**primary, 'pair_id': 'model_main', 'source_pair_ids': ['main_source']}
        self.write_rows(self.main / 'model_pairs.jsonl', [model_row])
        external.write_json(self.main / 'split_manifest.json', {'status': 'frozen', 'pairs_sha256': external.file_sha(self.main / 'model_pairs.jsonl')})
        self.write_rows(self.training / 'tokens.jsonl', [model_row])
        training_manifest = {'pairs_sha256': external.file_sha(self.main / 'model_pairs.jsonl'),
                             'split_sha256': external.file_sha(self.main / 'split_manifest.json'),
                             'tokens_sha256': external.file_sha(self.training / 'tokens.jsonl'),
                             'checkpoint_provenance_sha256': 'checkpoint'}
        external.write_json(self.training / 'manifest.json', training_manifest)
        independent, _ = partition_external([primary, self.row], self.components, {'main_source'})
        self.write_rows(self.ext / 'independent_native_pairs.jsonl', independent)
        self.external_manifest = {
            'main_model_pairs_sha256': external.file_sha(self.main / 'model_pairs.jsonl'),
            'main_split_manifest_sha256': external.file_sha(self.main / 'split_manifest.json'),
            'source_clustered_pairs_sha256': external.file_sha(self.audit / 'pairs_with_clusters.jsonl'),
            'source_overlap_audit_sha256': external.file_sha(self.audit / 'cluster_audit.json'),
            'artifact_sha256': {'independent_native_pairs.jsonl': external.file_sha(self.ext / 'independent_native_pairs.jsonl')},
            'independent_native': {'source_rows': 1}, 'policy': {}}
        external.write_json(self.ext / 'manifest.json', self.external_manifest)

    def write_rows(self, path, rows):
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows))

    def verify(self):
        return external.verify_sources(self.ext / 'manifest.json', self.audit, self.main, self.training)

    def test_external_hash_and_original_training_hash_are_enforced(self):
        rows, source = self.verify()
        self.assertEqual(len(rows), 1)
        original = (self.ext / 'independent_native_pairs.jsonl').read_text()
        (self.ext / 'independent_native_pairs.jsonl').write_text(original + '\n')
        with self.assertRaisesRegex(ValueError, 'file hash'):
            self.verify()
        (self.ext / 'independent_native_pairs.jsonl').write_text(original)
        manifest = json.loads((self.training / 'manifest.json').read_text())
        manifest['pairs_sha256'] = 'wrong'
        external.write_json(self.training / 'manifest.json', manifest)
        with self.assertRaisesRegex(ValueError, 'original training preparation'):
            self.verify()

    def test_overlap_is_rejected_even_when_component_file_hash_matches(self):
        audit = {'policy': {}, 'source_overlap_components': [{'pair_ids': ['main_source', self.row['pair_id']]}]}
        external.write_json(self.audit / 'cluster_audit.json', audit)
        self.external_manifest['source_overlap_audit_sha256'] = external.file_sha(self.audit / 'cluster_audit.json')
        external.write_json(self.ext / 'manifest.json', self.external_manifest)
        with self.assertRaisesRegex(ValueError, 'overlaps frozen primary'):
            self.verify()

    def test_external_evaluation_loads_adapter_against_original_training_only(self):
        rows, source = self.verify()
        prepared = self.root / 'external_prepared'
        prepared.mkdir()
        self.write_rows(prepared / 'tokens.jsonl', rows)
        manifest = {**source, 'task': 'reserved_external_native_RNA_source_diagnostic',
                    'tokens_sha256': external.file_sha(prepared / 'tokens.jsonl'), 'checkpoint_provenance_sha256': 'checkpoint',
                    'n_eligible_pairs': 1, 'scope_shift': {'training': 'CM region', 'external': 'putative native'}}
        external.write_json(prepared / 'manifest.json', manifest)
        adapter = self.root / 'selected_adapter'
        adapter.mkdir()
        training_manifest = json.loads((self.training / 'manifest.json').read_text())
        external.write_json(adapter / 'receipt.json', {'condition': 'protein', 'prepared_manifest': training_manifest, 'files': {}})
        selection_path = self.root / 'selection.json'
        selection = {'selection_metric': 'validation_nll_per_nt', 'test_accessed': False,
                     'identity': {'condition': 'protein', 'prepared_manifest': training_manifest},
                     'selected': {'adapter': str(adapter), 'adapter_receipt_sha256': external.file_sha(adapter / 'receipt.json'), 'validation_nll_per_nt': 1.0}}
        external.write_json(selection_path, selection)
        args = argparse.Namespace(external_prepared=prepared, training_prepared=self.training,
                                  selection=selection_path, pretrained=False, adapter=None, condition='protein',
                                  output=self.root / 'scored', seed=17, checkpoint=self.root / 'checkpoint',
                                  device='cpu', batch_size=1, threads=1)
        score = {'pair_id': rows[0]['pair_id'], 'evaluation_group': 'external_group',
                 'nll': 4.0, 'nll_per_nt': 1.0, 'nll_per_token': 1.0}
        def load(runtime, adapter=None, train=False):
            self.assertEqual(runtime.prepared, self.training)
            self.assertNotEqual(runtime.prepared, prepared)
            self.assertEqual(adapter, self.root / 'selected_adapter')
            self.assertFalse(train)
            return object()
        fake_torch = SimpleNamespace(set_num_threads=lambda number: None)
        with patch.dict(sys.modules, {'torch': fake_torch}), patch.object(external, 'seed_all'), \
             patch.object(external, 'load_model', side_effect=load), \
             patch.object(external, 'score_rows', return_value=[score]), \
             patch.object(external, 'likelihood_retrieval', return_value={'n_rt_candidates': 1, 'n_rna_candidates': 1}), \
             patch.object(external, 'likelihood_confidence', return_value={'n_evaluation_groups': 1}):
            result = external.evaluate(args)
        self.assertFalse(result['external_used_for_model_selection'])
        self.assertFalse(result['family_oracle_used'])
        selection['test_accessed'] = True
        external.write_json(selection_path, selection)
        with self.assertRaisesRegex(ValueError, 'validation-only'):
            external.selected_adapter(selection_path, None, 'protein', training_manifest)


if __name__ == '__main__':
    unittest.main()

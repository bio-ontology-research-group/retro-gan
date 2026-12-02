import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from retro_gan.models import joint_msa_provenance as msa


class DerivedMSAProvenanceTests(unittest.TestCase):
    def setUp(self):
        base = Path(__file__).resolve().parents[1] / 'outputs' / 'test-derived-msa'
        base.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.pair = {'pair_id': 'train-pair', 'split': 'train', 'evaluation_group': 'train-group',
                     'rt_sequence': 'MAG', 'rna_sequence': 'ACGU',
                     'rt_sha256': hashlib.sha256(b'MAG').hexdigest(),
                     'rna_sha256': hashlib.sha256(b'ACGU').hexdigest()}
        self.donors = {self.pair['rt_sha256']: {'sequence': 'MAG', 'source_train_pairs': [
            {k: self.pair[k] for k in ('pair_id', 'split', 'evaluation_group')}]}}

    def write(self, name, payload):
        path = self.root / name
        path.write_text(json.dumps(payload))
        return path

    def test_donor_index_reconstructed_from_training_not_self_reported(self):
        msa.verify_training_donors(self.donors, [self.pair])
        for change in ('validation_donor', 'wrong_group', 'extra_pair', 'wrong_sequence'):
            donors = copy.deepcopy(self.donors)
            row = donors[self.pair['rt_sha256']]
            if change == 'validation_donor': row['source_train_pairs'][0]['split'] = 'validation'
            if change == 'wrong_group': row['source_train_pairs'][0]['evaluation_group'] = 'heldout'
            if change == 'extra_pair': row['source_train_pairs'].append(copy.deepcopy(row['source_train_pairs'][0]))
            if change == 'wrong_sequence': row['sequence'] = 'AAA'
            with self.subTest(change=change), self.assertRaises(ValueError):
                msa.verify_training_donors(donors, [self.pair])

    def test_only_protein_msa_field_may_change(self):
        original = {'version': 1, 'sequences': [
            {'protein': {'id': 'A', 'sequence': 'MAG', 'msa': 'empty'}},
            {'rna': {'id': 'B', 'sequence': 'ACGU'}}]}
        source = self.write('original.json', original)
        a3m = self.root / 'protein.a3m'; a3m.write_text('>query\nMAG\n')
        derived = copy.deepcopy(original); derived['sequences'][0]['protein']['msa'] = str(a3m)
        target = self.write('derived.json', derived)
        self.assertEqual(msa.verify_input_change(source, target, a3m, self.pair), msa.sha(target))
        for change in ('rna', 'protein', 'msa', 'extra'):
            bad = copy.deepcopy(derived)
            if change == 'rna': bad['sequences'][1]['rna']['sequence'] = 'AAAA'
            if change == 'protein': bad['sequences'][0]['protein']['sequence'] = 'AAA'
            if change == 'msa': bad['sequences'][0]['protein']['msa'] = str(self.root / 'foreign.a3m')
            if change == 'extra': bad['templates'] = ['foreign.cif']
            self.write('derived.json', bad)
            with self.subTest(change=change), self.assertRaises(ValueError):
                msa.verify_input_change(source, target, a3m, self.pair)

    def test_tampered_msa_fails_reference_hash(self):
        path = self.root / 'protein.a3m'; path.write_text('>query\nMAG\n')
        ref = {'path': str(path), 'sha256': msa.sha(path)}
        msa.reference(ref, 'a3m')
        path.write_text('>query\nAAA\n')
        with self.assertRaises(ValueError): msa.reference(ref, 'a3m')

    def test_cohort_retains_missing_predictions_and_rejects_case_binding_changes(self):
        rows = [{'case_id': str(i), 'pair_id': 'p' + str(i), 'evaluation_group': 'g' + str(i),
                 'split': 'train' if i < 33 else 'validation', 'prediction_status': 'missing'}
                for i in range(49)]
        expected = {r['case_id']: copy.deepcopy(r) for r in rows}
        self.assertEqual(len(msa.verify_cohort(rows, expected, 'fixture')), 49)
        for change in ('drop_failure', 'duplicate', 'wrong_pair', 'wrong_group', 'wrong_split'):
            bad = copy.deepcopy(rows)
            if change == 'drop_failure': bad.pop()
            if change == 'duplicate': bad[-1] = copy.deepcopy(bad[0])
            if change == 'wrong_pair': bad[0]['pair_id'] = 'p1'
            if change == 'wrong_group': bad[0]['evaluation_group'] = 'g1'
            if change == 'wrong_split': bad[0]['split'] = 'validation'
            with self.subTest(change=change), self.assertRaises(ValueError):
                msa.verify_cohort(bad, expected, 'fixture')

    def test_calibration_path_rebase_changes_actual_input_hash_not_molecules(self):
        original = {'version': 1, 'sequences': [
            {'protein': {'id': 'A', 'sequence': 'MAG', 'msa': 'empty'}},
            {'rna': {'id': 'B', 'sequence': 'ACGU'}}]}
        source = self.write('original.json', original)
        hashes = []
        for label in ('calibration', 'panel'):
            a3m = self.root / (label + '.a3m'); a3m.write_text('>query\nMAG\n')
            derived = copy.deepcopy(original); derived['sequences'][0]['protein']['msa'] = str(a3m)
            native = self.write(label + '.json', derived)
            hashes.append(msa.verify_input_change(source, native, a3m, self.pair))
        self.assertNotEqual(hashes[0], hashes[1])
        self.assertEqual(msa.sha(self.root / 'calibration.a3m'), msa.sha(self.root / 'panel.a3m'))

    def test_qualified_case_binding_rejected_before_reading_files(self):
        original = {'case_id': 'one', **self.pair}
        context = {'cases': {'one': {**original, 'prediction_status': 'completed'}},
                   'original_cases': {'one': original}}
        for change in ('pair_id', 'evaluation_group', 'split'):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'original frozen case'):
                msa.verify_qualified_case(context, {**original, change: 'foreign'}, {})

    def test_incomplete_condition_cannot_enter_training_provenance(self):
        for status, ready in [('assessment_complete', False), ('verification_incomplete', True), ('verification_incomplete', False)]:
            path=self.write('incomplete.json', {'schema_version':'retro_gan.derived_teacher.v1',
                'condition_id':msa.CONDITION_ID,'status':status,'ready_for_qualification':ready})
            with self.subTest(status=status,ready=ready), self.assertRaisesRegex(ValueError,'assessment/provenance is incomplete'):
                msa.load_condition(path,None,None,None,[])

    def test_qualified_subset_is_all_passing_cases_and_missing_assessment_is_not_failure(self):
        rows = {}
        for label, status, passes in [('pass1', 'assessed', True), ('pass2', 'assessed', True),
                                      ('fail', 'assessed', False), ('invalid', 'invalid_or_unassessable', False)]:
            path = self.write(label + '.json', {'status': status, 'quality_gate': {'joint_quality_pass': passes}})
            rows[label] = {'prediction_status': 'completed',
                           'refs': {'assessment': {'path': str(path), 'sha256': msa.sha(path)}}}
        rows['missing'] = {'prediction_status': 'missing', 'refs': {'assessment': None}}
        context = {'cases': rows}
        qualified = [{'case_id': 'pass1'}, {'case_id': 'pass2'}]
        msa.verify_qualified_inventory(context, qualified)
        for changed in [qualified[:1], qualified + [{'case_id': 'fail'}], qualified + [qualified[0]]]:
            with self.assertRaisesRegex(ValueError, 'exactly all passing'):
                msa.verify_qualified_inventory(context, changed)
        rows['missing']['prediction_status'] = 'completed'
        with self.assertRaisesRegex(ValueError, 'artifact reference'):
            msa.verify_qualified_inventory(context, qualified)

    def test_confidence_and_input_are_bound_to_actual_execution_and_filter(self):
        structure = self.root / 'model.cif'; structure.write_text('test structure')
        confidence = self.write('confidence.json', {'score': .7})
        execution = {'status': 'completed', 'input_sha256': 'actual-derived-input',
                     'settings_sha256': msa.SETTINGS_SHA, 'cache': {'checkpoint_sha256': msa.CHECKPOINT_SHA},
                     'source_sha256': {'boltz.main': msa.BOLTZ_MAIN_SHA, 'offline_runner': msa.GENERIC_WORKER_SHA},
                     'condition': msa.CONDITION_ID, 'seed': 17,
                     'sample_rank': 0, 'core_model_modified': False,
                     'artifacts': {p.name: {'sha256': msa.sha(p), 'bytes': p.stat().st_size}
                                   for p in (structure, confidence)}}
        path = self.write('execution.json', execution)
        receipt = {'status': 'assessed', 'quality_gate': {'joint_quality_pass': True},
                   'input_structure_sha256': msa.sha(structure), 'confidence_sha256': msa.sha(confidence),
                   'expected_input_sha256': 'actual-derived-input', 'policy_sha256': 'fixed-policy'}
        msa.verify_prediction_artifacts(path, structure, confidence, receipt, 'actual-derived-input', 'fixed-policy')
        for key in ('confidence_sha256', 'input_structure_sha256', 'expected_input_sha256', 'policy_sha256'):
            bad = {**receipt, key: 'changed'}
            with self.subTest(key=key), self.assertRaises(ValueError):
                msa.verify_prediction_artifacts(path, structure, confidence, bad, 'actual-derived-input', 'fixed-policy')
        confidence.write_text('{"score":1}')
        with self.assertRaisesRegex(ValueError, 'execution inventory'):
            msa.verify_prediction_artifacts(path, structure, confidence, receipt, 'actual-derived-input', 'fixed-policy')

    def test_reviewed_worker_and_original_calibration_draw_are_required(self):
        structure = self.root / 'model.cif'; structure.write_text('fixture structure')
        confidence = self.write('confidence.json', {})
        execution = {'status': 'completed', 'input_sha256': 'actual', 'settings_sha256': msa.SETTINGS_SHA,
            'cache': {'checkpoint_sha256': msa.CHECKPOINT_SHA},
            'source_sha256': {'boltz.main': msa.BOLTZ_MAIN_SHA, 'offline_runner': msa.GENERIC_WORKER_SHA},
            'condition': msa.CONDITION_ID, 'seed': 17, 'sample_rank': 0, 'core_model_modified': False,
            'artifacts': {p.name: {'sha256': msa.sha(p), 'bytes': p.stat().st_size} for p in (structure, confidence)}}
        receipt = {'status': 'assessed', 'quality_gate': {'joint_quality_pass': True},
            'input_structure_sha256': msa.sha(structure), 'confidence_sha256': msa.sha(confidence),
            'expected_input_sha256': 'actual', 'policy_sha256': 'policy'}
        path = self.write('execution.json', execution)
        def verify(**kwargs):
            return msa.verify_prediction_artifacts(path, structure, confidence, receipt, 'actual', 'policy', **kwargs)
        verify()
        for worker in ('arbitrary-worker', msa.CALIBRATION_WORKER_SHA):
            self.write('execution.json', {**execution, 'source_sha256': {**execution['source_sha256'], 'offline_runner': worker}})
            with self.subTest(worker=worker), self.assertRaisesRegex(ValueError, 'Prediction worker'):
                verify()
        calibration = {**execution, 'source_sha256': {**execution['source_sha256'], 'offline_runner': msa.CALIBRATION_WORKER_SHA},
            'condition': 'TRAIN-only-protein-MSA-calibration; separate from frozen no-MSA v1',
            'slurm_job_id': msa.CALIBRATION_JOB_ID}
        self.write('execution.json', calibration)
        verify(case_id=msa.CALIBRATION_CASE_ID, calibration_reuse=True)
        with self.assertRaisesRegex(ValueError, 'original case and prediction job'):
            verify(case_id='another-training-case', calibration_reuse=True)
        self.write('execution.json', {**calibration, 'slurm_job_id': 'another-draw'})
        with self.assertRaisesRegex(ValueError, 'original case and prediction job'):
            verify(case_id=msa.CALIBRATION_CASE_ID, calibration_reuse=True)
        self.write('execution.json', {**calibration, 'source_sha256': execution['source_sha256']})
        with self.assertRaisesRegex(ValueError, 'Prediction worker'):
            verify(case_id=msa.CALIBRATION_CASE_ID, calibration_reuse=True)

    def test_native_gate_requires_reviewed_parser_and_complete_unchanged_features(self):
        # Synthetic artifact graph tests integrity checks, not native scientific validation.
        inp = self.write('native_input.yaml', {'sequences': []})
        original = self.write('original.yaml', {})
        a3m = self.root / 'query.a3m'; a3m.write_text('>query\nMAG\n')
        processed = self.root / 'processed'
        (processed / 'msa').mkdir(parents=True)
        (processed / 'structures').mkdir()
        native = processed / 'msa/native_input_0.npz'; native.write_bytes(b'msa fixture')
        structure = processed / 'structures/native_input.npz'; structure.write_bytes(b'structure fixture')
        manifest = processed / 'manifest.json'; manifest.write_text('{}')
        files = {str(p.relative_to(processed)): {'sha256': msa.sha(p), 'bytes': p.stat().st_size}
                 for p in (native, structure, manifest)}
        prepared = self.write('prepared.json', {'input_sha256': msa.sha(inp),
            'settings_sha256': msa.SETTINGS_SHA, 'cache': {'checkpoint_sha256': msa.CHECKPOINT_SHA},
            'source_sha256': {'boltz.main': msa.BOLTZ_MAIN_SHA},
            'processed_files': files, 'processed_manifest_sha256': msa.sha(manifest)})
        gate = {'schema_version': 'retro_gan.boltz_native_features.v1',
            'status': 'native_protein_MSA_parser_verified', 'audit_implementation_sha256': 'reviewed',
            'source_sha256': {'native': 'reviewed-parser'}, 'case_id': 'one',
            'prepared_receipt_sha256': msa.sha(prepared), 'input_sha256': msa.sha(inp),
            'original_input_sha256': msa.sha(original), 'A3M_sha256': msa.sha(a3m),
            'molecular_identity': {'protein_sha256': self.pair['rt_sha256'],
                'rna_sha256': self.pair['rna_sha256'], 'protein_length': 3, 'rna_length': 4},
            'query_columns': 3, 'raw_A3M_rows': 1, 'native_deduplicated_rows': 1,
            'protein_chain_native_MSA_id': 'native_input_0', 'RNA_chain_native_MSA_id': -1,
            'all_native_residue_tokens_match_A3M': True,
            'all_insertion_deletion_features_match_A3M': True,
            'processed_MSA_matches_direct_native_parser': True,
            'native_polymer_residue_tokens_match_input': True,
            'processed_files': files, 'processed_MSA_path': str(native),
            'processed_MSA_sha256': msa.sha(native),
            'processed_array_content_sha256': {
                'msa/{record}_0.npz': {'residues': 'a' * 64},
                'structures/{record}.npz': {'residues': 'b' * 64}}}
        gate_path = self.write('gate.json', gate)
        def verify():
            return msa.verify_native_gate(gate_path, prepared, inp, original, a3m, 'one', self.pair)
        with patch.object(msa, 'GATE_IMPLEMENTATION_SHA', 'reviewed'), patch.object(msa, 'NATIVE_PARSER_SHA', {'native': 'reviewed-parser'}):
            verify()
            for field, value in [('source_sha256', {'native': 'other'}),
                                 ('audit_implementation_sha256', 'other'),
                                 ('prepared_receipt_sha256', 'other'),
                                 ('native_polymer_residue_tokens_match_input', False),
                                 ('processed_array_content_sha256', {'msa/{record}_0.npz': {'residues': 'a'*64}})]:
                self.write('gate.json', {**gate, field: value})
                with self.subTest(field=field), self.assertRaises(ValueError): verify()
            self.write('gate.json', gate)
            structure.write_bytes(b'tampered structure features')
            with self.assertRaisesRegex(ValueError, 'Processed artifact changed'): verify()


if __name__ == '__main__':
    unittest.main()

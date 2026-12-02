#!/usr/bin/env python3
"""CPU-only native preprocessing and feature attestation for the fixed49 MSA cases."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from retro_gan.data import boltz_native_features as audit

ALIGNMENT_MANIFEST_SHA = 'ad6dffb4873e97035bba245503f83ed911f717aa8cc156d953a8c59b3bb2c75a'
PILOT = 'train_a9d3ec82f5a81610'


def write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=Path('data/structure_reference/boltz_full49_train_msa_v1/manifest.json'))
    p.add_argument('--source-panel', type=Path, default=Path('data/structure_reference/boltz_panel_v1/manifest.json'))
    p.add_argument('--output', type=Path, default=Path('outputs/joint-boltz-full49-training-msa-v1'))
    p.add_argument('--settings', type=Path, required=True)
    p.add_argument('--cache', type=Path, default=Path('checkpoints/boltz2'))
    a = p.parse_args()
    if a.output.exists():raise ValueError('Use a new native-preparation output directory')
    if audit.sha(a.manifest) != ALIGNMENT_MANIFEST_SHA:raise ValueError('Full49 alignment manifest changed')
    manifest = json.loads(a.manifest.read_text());assert manifest['all49_retained'] and len(manifest['cases']) == 49
    worker = Path(__file__).with_name('run_boltz_training_msa_case.py')
    a.output.mkdir(parents=True);(a.output / 'cases').mkdir();(a.output / 'logs').mkdir()
    records = []
    identity = {'alignment_manifest_sha256': audit.sha(a.manifest), 'source_panel_sha256': audit.sha(a.source_panel), 'worker_sha256': audit.sha(worker), 'native_gate_implementation_sha256': audit.sha(audit.__file__), 'preprocessor_sha256': audit.sha(__file__), 'settings_sha256': audit.sha(a.settings)}
    write(a.output / 'native_preparation_execution.json', {'status': 'running', 'identity': identity, 'prediction_performed': False})
    for case in manifest['cases']:
        cid = case['case_id'];folder = a.output / 'cases' / cid;inp = a.manifest.parent / case['input_path']
        command = [sys.executable, str(worker), '--phase', 'prepare', '--case-id', cid, '--derived-manifest', str(a.manifest), '--derived-manifest-sha256', ALIGNMENT_MANIFEST_SHA, '--input', str(inp), '--cache', str(a.cache), '--settings', str(a.settings), '--output', str(folder)]
        record = {'case_id': cid, 'pair_id': case['pair_id'], 'split': case['split'], 'evaluation_group': case['evaluation_group'], 'command': command, 'status': 'failed'}
        try:
            with (a.output / 'logs' / (cid + '.log')).open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            gate = audit.audit(cid, inp, folder, a.source_panel)
            write(folder / 'native_msa_gate.json', gate)
            record.update(status='native_features_verified', prepared=audit.ref(folder / 'prepared.json'), native_feature_gate=audit.ref(folder / 'native_msa_gate.json'), native_rows=gate['native_deduplicated_rows'], query_columns=gate['query_columns'])
        except Exception as exc:
            record['error'] = repr(exc)
        records.append(record)
        write(a.output / 'native_preparation_progress.json', {'identity': identity, 'planned_cases': 49, 'completed_cases': len(records), 'cases': records})
    reuse_result = {'status': 'not_available', 'original_draw_preserved': True}
    if next(r for r in records if r['case_id'] == PILOT)['status'] == 'native_features_verified':
        try:
            source_root = Path('outputs/joint-boltz-training-msa-v1')
            source_input = Path('data/structure_reference/boltz_train_msa_calibration_v1/native_input.yaml')
            folder = a.output / 'calibration_reuse';folder.mkdir()
            source_gate = audit.audit(PILOT, source_input, source_root, a.source_panel)
            write(folder / 'source_native_feature_attestation.json', source_gate)
            derived_gate = json.loads((a.output / 'cases' / PILOT / 'native_msa_gate.json').read_text())
            audit.compare_gates(source_gate, derived_gate)
            reuse_result = {'status': 'native_features_equal_actual_execution_binding_pending', 'source_native_feature_attestation': audit.ref(folder / 'source_native_feature_attestation.json'), 'derived_gate': audit.ref(a.output / 'cases' / PILOT / 'native_msa_gate.json'), 'full_processed_arrays_equal': True, 'nonarray_molecular_files_equal': True, 'original_draw_preserved': True, 'second_prediction_allowed': False}
        except Exception as exc:
            reuse_result = {'status': 'failed', 'error': repr(exc), 'original_draw_preserved': True, 'second_prediction_allowed': False}
    write(a.output / 'native_preparation_manifest.json', {'identity': identity, 'planned_cases': 49, 'cases': records, 'calibration_feature_equivalence': reuse_result, 'native_verified_cases': sum(r['status'] == 'native_features_verified' for r in records), 'prediction_performed': False, 'no_failed_case_discarded': True})
    success = all(r['status'] == 'native_features_verified' for r in records) and reuse_result['status'] == 'native_features_equal_actual_execution_binding_pending'
    write(a.output / 'native_preparation_execution.json', {'status': 'completed' if success else 'completed_with_failures', 'identity': identity, 'prediction_performed': False})
    print(json.dumps({'verified': sum(r['status'] == 'native_features_verified' for r in records), 'planned': 49, 'pilot_feature_equivalence': reuse_result['status']}))
    if not success:raise SystemExit(1)


if __name__ == '__main__':main()

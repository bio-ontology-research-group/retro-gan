#!/usr/bin/env python3
"""Account for every frozen Boltz case after GPU completion, failure, or timeout."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


EXPECTED_MANIFEST_SHA256 = 'fe7190f739549a27d2e76e87f06e85a6e52fc1bf241c7c5c8e471d6ba180a9ae'
EXPECTED_SETTINGS_SHA256 = '8c592f2023e6e57bf0e21520e86500f50270a90ab91efa5d73439bd2b128e8f9'
EXPECTED_POLICY_SHA256 = '9363ff8b2b2457b9f82d33c301d530f418c686ce30ac88843200f804f727e324'
EXPECTED_CHECKPOINT_SHA256 = '090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1'
EXPECTED_SOURCE_SHA256 = {
    'offline_runner': '308ffaf435d738899b4e46be86986b42567b4b6f7fd76875b165323950c159ff',
    'boltz.main': 'b5ded4dac1552af2e079c335d56e64ea580b4d5ca0202a9542385ce3e318c3b3',
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(manifest_path, root, policy, assessment_exit_status):
    if sha(manifest_path) != EXPECTED_MANIFEST_SHA256 or sha(policy) != EXPECTED_POLICY_SHA256:
        raise ValueError('Manifest or quality policy differs from the frozen49 panel')
    manifest = json.loads(manifest_path.read_text())
    if len(manifest['cases']) != 49 or len({r['case_id'] for r in manifest['cases']}) != 49:
        raise ValueError('Frozen panel must contain exactly49 unique cases')
    records = []
    for source in manifest['cases']:
        case_id = source['case_id']
        folder = root / 'cases' / case_id
        execution, failed, assessment = (folder / n for n in ('execution.json', 'failed_process.json', 'quality_assessment.json'))
        record = {'case_id': case_id, 'split': source['split'], 'prediction_status': 'not_started', 'joint_quality_pass': False}
        if failed.exists():
            record['prediction_status'] = 'worker_failed'
            record['failed_process_sha256'] = sha(failed)
        if execution.exists():
            e = json.loads(execution.read_text())
            record['execution_sha256'] = sha(execution)
            record['prediction_status'] = {'running': 'interrupted_or_unfinished', 'failed': 'worker_failed', 'completed': 'completed'}.get(e['status'], 'unknown_execution_status')
            if e['status'] == 'completed':
                base = f'boltz_results_{case_id}/predictions/{case_id}/'
                required = [base + case_id + '_model_0.cif', base + 'confidence_' + case_id + '_model_0.json', base + 'plddt_' + case_id + '_model_0.npz']
                record['artifact_errors'] = [p for p in required if not (folder / p).is_file() or sha(folder / p) != e.get('artifacts', {}).get(p, {}).get('sha256')]
                if record['artifact_errors']:
                    record['prediction_status'] = 'artifact_verification_failed'
            identity_failures = []
            for key, expected in [('input_sha256', source['input_sha256']), ('settings_sha256', EXPECTED_SETTINGS_SHA256), ('source_sha256', EXPECTED_SOURCE_SHA256)]:
                if e.get(key) != expected:
                    identity_failures.append(key)
            if e.get('cache', {}).get('checkpoint_sha256') != EXPECTED_CHECKPOINT_SHA256:
                identity_failures.append('checkpoint_sha256')
            if identity_failures:
                record['prediction_status'] = 'execution_identity_failed'
                record['identity_failure_fields'] = identity_failures
        if assessment.exists():
            a = json.loads(assessment.read_text())
            record['assessment_sha256'] = sha(assessment)
            record['assessment_status'] = a.get('status')
            if a.get('status') == 'assessed':
                expected_structure = folder / f'boltz_results_{case_id}/predictions/{case_id}/{case_id}_model_0.cif'
                if a['policy_sha256'] != sha(policy) or a['expected_input_sha256'] != source['input_sha256'] or not expected_structure.exists() or a['input_structure_sha256'] != sha(expected_structure):
                    record['assessment_status'] = 'identity_failed'
                else:
                    record['joint_quality_pass'] = record['prediction_status'] == 'completed' and a['quality_gate']['joint_quality_pass']
                    record['quality_failure_reasons'] = a['quality_gate']['failure_reasons']
        else:
            record['assessment_status'] = 'missing'
        records.append(record)
    assert len({r['case_id'] for r in records}) == len(records)
    return {'manifest_sha256': sha(manifest_path), 'policy_sha256': sha(policy), 'expected_settings_sha256': EXPECTED_SETTINGS_SHA256, 'expected_source_sha256': EXPECTED_SOURCE_SHA256, 'expected_checkpoint_sha256': EXPECTED_CHECKPOINT_SHA256, 'expected_cases': len(records), 'assessment_process_exit_status': assessment_exit_status, 'prediction_counts': dict(Counter(r['prediction_status'] for r in records)), 'assessment_counts': dict(Counter(r['assessment_status'] for r in records)), 'qualified_counts': {s: sum(r['split'] == s and r['joint_quality_pass'] for r in records) for s in ('train', 'validation')}, 'all_planned_cases_retained': True, 'cases': records}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest', 'root', 'policy', 'output'):
        p.add_argument('--' + flag, type=Path, required=True)
    p.add_argument('--assessment-exit-status', type=int, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Final outcome report already exists; do not overwrite')
    report = summarize(a.manifest, a.root, a.policy, a.assessment_exit_status)
    a.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'cases'}))


if __name__ == '__main__':
    main()

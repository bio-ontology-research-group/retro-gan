#!/usr/bin/env python3
"""Dispatch one frozen MSA case exactly once; never redraw calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

PILOT = 'train_a9d3ec82f5a81610'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mapping(plan, manifest):
    expected = [r['case_id'] for r in manifest['cases'] if r['case_id'] != PILOT]
    if len(manifest['cases']) != 49 or len(set(expected)) != 48 or plan['cases'] != expected:
        raise ValueError('Require exactly the frozen48 cases, excluding calibration')
    return {r['case_id']: r for r in manifest['cases']}


def claim(folder, identity):
    if (folder / 'execution.json').exists() or (folder / 'failed_process.json').exists():
        return False
    with (folder / 'failed_process.json').open('x') as stream:
        json.dump({**identity, 'status': 'dispatch_started_without_completion'}, stream, indent=2)
        stream.flush(); os.fsync(stream.fileno())
    return True


def completed(folder):
    path = folder / 'execution.json'
    if not path.exists():return False
    receipt = json.loads(path.read_text())
    if receipt.get('status') != 'completed':return False
    base = 'boltz_results_native_input/predictions/native_input/'
    for name in ('native_input_model_0.cif', 'confidence_native_input_model_0.json', 'plddt_native_input_model_0.npz'):
        relative = base + name
        if not (folder / relative).is_file() or sha(folder / relative) != receipt.get('artifacts', {}).get(relative, {}).get('sha256'):
            return False
    return True


def calibration_identity(plan):
    folder = Path(plan['calibration_root'])
    if not completed(folder):raise ValueError('Original calibration resource pilot is not complete')
    receipt = json.loads((folder / 'execution.json').read_text())
    expected = plan['calibration_execution_identity']
    for key in ('input_sha256', 'prepared_receipt_sha256', 'native_msa_gate_sha256', 'settings_sha256', 'seed', 'sample_rank', 'slurm_job_id', 'condition'):
        if receipt.get(key) != expected[key]:raise ValueError('Calibration execution identity differs: ' + key)
    if receipt.get('core_model_modified') is not False or expected.get('core_model_modified') is not False:
        raise ValueError('Calibration core model must be unchanged')
    if receipt.get('source_sha256', {}).get('offline_runner') != expected['worker_sha256']:
        raise ValueError('Calibration source identity differs')
    if receipt.get('cache', {}).get('checkpoint_sha256') != expected['checkpoint_sha256']:
        raise ValueError('Calibration checkpoint differs')
    return sha(folder / 'execution.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--case-index', type=int, choices=range(48), required=True)
    a = p.parse_args(); plan = json.loads(a.plan.read_text())
    for name, digest in plan['pinned_files'].items():
        if sha(name) != digest:raise ValueError('Frozen identity changed: ' + name)
    pilot_execution_sha = calibration_identity(plan)
    manifest = json.loads(Path(plan['alignment_manifest']).read_text())
    source = mapping(plan, manifest)
    preparation = json.loads(Path(plan['native_preparation_manifest']).read_text())
    if preparation['native_verified_cases'] != 49 or len(preparation['cases']) != 49:
        raise ValueError('All49 native features must be verified before prediction')
    case_id = plan['cases'][a.case_index]; row = source[case_id]
    prepared_row = next(r for r in preparation['cases'] if r['case_id'] == case_id)
    for key in ('prepared', 'native_feature_gate'):
        ref = prepared_row[key]
        if sha(ref['path']) != ref['sha256']:raise ValueError('Native preparation changed: ' + key)
    folder = Path(plan['output_root']) / 'cases' / case_id
    input_path = Path(plan['alignment_manifest']).parent / row['input_path']
    if sha(input_path) != row['input_sha256']:raise ValueError('Derived input changed')
    identity = {'case_id': case_id, 'phase': 'predict', 'plan_sha256': sha(a.plan),
                'slurm_job_id': os.environ['SLURM_JOB_ID'], 'array_index': a.case_index,
                'preserved_calibration_execution_sha256': pilot_execution_sha}
    if not claim(folder, identity):
        print(json.dumps({**identity, 'status': 'preserved_existing_attempt'}))
        raise SystemExit(0 if completed(folder) else 1)
    command = [sys.executable, plan['worker'], '--phase', 'predict', '--case-id', case_id,
               '--derived-manifest', plan['alignment_manifest'], '--derived-manifest-sha256',
               plan['pinned_files'][plan['alignment_manifest']], '--cache', 'checkpoints/boltz2',
               '--input', str(input_path), '--output', str(folder), '--settings', plan['settings']]
    result = {**identity, 'command': command}; start = time.monotonic()
    try:
        with (folder / 'array_prediction.log').open('x') as stream:
            process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=False)
        result.update(returncode=process.returncode,
                      status='completed' if process.returncode == 0 and completed(folder) else 'failed')
    except Exception as error:
        result.update(status='failed', error=repr(error))
    finally:
        result['elapsed_seconds'] = time.monotonic() - start
        temporary = folder / 'failed_process.json.dispatch-writing'
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(folder / 'failed_process.json')
    print(json.dumps(result))
    if result['status'] != 'completed':raise SystemExit(1)


if __name__ == '__main__':main()

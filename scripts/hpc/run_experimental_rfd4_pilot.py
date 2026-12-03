#!/usr/bin/env python3
"""Validate and dispatch one explicitly approved 25-update supplementary pilot."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ADAPTER_SHA = '32dbc75089397f578dda6ac75caff1292fd59be07e059097d3532a8d0a756d48'
ENGINE_SHA = '218e8306136b25c08b85ff47d1b29ebf426fea6ead673919f4598d777505ae60'
BASELINE_SHA = '21b96f934157f8e3067b5b2001d6ece93160bc6a954fdc74dcbd4eb75332a838'
LOCK_SHA = '6684a622a587af48cb6a96824cd071afd493168865dd4236f510a2b82b3d3c89'
OUTPUT = Path('outputs/experimental-rfd4-fragments-v1-train-pilot/train')
RESOURCES = Path('outputs/experimental-rfd4-fragments-v1-train-pilot')
SOFTWARE = ['torch', 'atomworks', 'biotite', 'lightning', 'peft']
RESOURCE_PRESETS = {
    family: {'GPU_family': family, 'minimum_GPU_bytes': memory, 'GPU_count': 1,
             'CPUs': 8, 'host_memory_GiB': 64, 'wall_minutes': 30}
    for family, memory in [('H100', 80_000_000_000), ('H200', 140_000_000_000)]
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def checked(ref, expected=None):
    if not isinstance(ref, dict) or not isinstance(ref.get('path'), str) or not isinstance(ref.get('sha256'), str):
        raise ValueError('Actual pinned runtime reference is missing')
    path = Path(ref['path'])
    if not path.is_file() or path.is_symlink() or sha(path) != ref['sha256'] or (expected and ref['sha256'] != expected):
        raise ValueError('Changed runtime reference: ' + str(path))
    return path


def validate_plan(plan):
    if (plan.get('status') != 'parent_approved_experimental_fragment_training'
            or plan.get('study_id') != 'experimental_fragments_v1'
            or plan.get('gpu_pilot_authorized') is not True
            or plan.get('max_updates_this_run') != 25 or plan.get('learning_rate') != 1e-5
            or plan.get('implementation_sha256') != ADAPTER_SHA
            or plan.get('baseline_execution_sha256') != BASELINE_SHA
            or plan.get('resume') is not None):
        raise ValueError('Only separately approved first25-update experimental pilot is allowed')
    resources = plan.get('resources', {})
    if resources.get('GPU_family') not in RESOURCE_PRESETS or resources != RESOURCE_PRESETS[resources['GPU_family']]:
        raise ValueError('Prospective bounded pilot resources changed')
    if plan.get('output') != str(OUTPUT):
        raise ValueError('Separate fixed supplementary output required')


def validate(path, digest):
    plan_path = checked({'path': str(path), 'sha256': digest}); plan = read(plan_path); validate_plan(plan)
    refs = plan['refs']; snapshot_manifest = checked(refs['source_manifest'])
    snapshot = snapshot_manifest.parent
    for line in snapshot_manifest.read_text().splitlines():
        h, name = line.split('  ', 1)
        if Path(name).is_absolute() or '..' in Path(name).parts:
            raise ValueError('Invalid snapshot member')
        checked({'path': str(snapshot/name), 'sha256': h})
    checked(refs['dispatcher'], sha(__file__)); checked(refs['launcher'])
    adapter = importlib.import_module('retro_gan.models.experimental_rfd4_training')
    for name, digest in [('experimental_rfd4_training', ADAPTER_SHA), ('joint_rfd4_training', ENGINE_SHA)]:
        module = importlib.import_module('retro_gan.models.' + name)
        expected = (snapshot/'src/retro_gan/models'/f'{name}.py').resolve()
        if Path(module.__file__).resolve() != expected or sha(expected) != digest:
            raise ValueError('Imported scientific implementation differs from CPU snapshot')
    prepared_path = checked(refs['prepared_manifest'], plan['prepared_manifest_sha256'])
    prepared = read(prepared_path)
    inventory = read(checked(prepared['evidence_manifest'])); protocol = read(checked(prepared['study_protocol']))
    adapter.validate_prepared(prepared, inventory, protocol)
    if prepared.get('implementation_sha256') != ADAPTER_SHA:
        raise ValueError('CPU preparation used a different experimental adapter')
    rows = prepared['cases'] + prepared['evaluation_cases']
    for row in rows:
        checked({'path': str(prepared_path.parent/row['cache']), 'sha256': row['cache_sha256']})
        checked({'path': str(prepared_path.parent/row['case_id']/'input.cif'), 'sha256': row['input_cif_sha256']})
        if read(prepared_path.parent/row['case_id']/'gate.json') != row:
            raise ValueError('Actual per-case native gate differs')
    postcheck = read(checked(refs['CPU_postcheck'])); runtime = read(checked(refs['CPU_runtime']))
    parent_cpu = read(checked(refs['CPU_parent_review']))
    if (parent_cpu.get('status') != 'parent_verified_five_native_experimental_CPU_gates'
            or parent_cpu.get('prepared_manifest', {}).get('sha256') != refs['prepared_manifest']['sha256']
            or parent_cpu.get('source_snapshot_manifest_sha256') != refs['source_manifest']['sha256']
            or parent_cpu.get('adapter_sha256') != ADAPTER_SHA):
        raise ValueError('Independent parent CPU review does not bind actual preparation')
    if (postcheck.get('status') != 'five_actual_native_AE_gates_verified'
            or set(postcheck.get('case_ids', [])) != {r['case_id'] for r in rows}
            or postcheck.get('scientific_training_executed') is not False
            or postcheck.get('generated_samples') != 0
            or runtime.get('source_snapshot_manifest_sha256') != refs['source_manifest']['sha256']
            or runtime.get('cuda_initialized') is not False):
        raise ValueError('Actual CPU execution/postcheck evidence required')
    baseline_path = checked(refs['baseline_execution'], BASELINE_SHA); baseline = read(baseline_path)
    if baseline.get('adapted') is not False or baseline.get('exit_code') != 0 or baseline.get('release') != prepared['release']:
        raise ValueError('Successful unchanged RFD4 checkpoint execution required')
    checked(refs['environment_lock'], LOCK_SHA)
    actual = {name: importlib.metadata.version(name) for name in SOFTWARE}
    if actual != runtime['software']:
        raise ValueError('Training software differs from successful CPU gate')
    return plan, prepared_path, baseline_path


def command(plan_path, digest, prepared, baseline):
    return [sys.executable, '-m', 'retro_gan.models.experimental_rfd4_training', 'train',
            '--source', 'outputs/tools/rfd4-db115afc', '--bundle', 'checkpoints/joint-codesign/rfd4',
            '--prepared', str(prepared.parent), '--prepared-sha256', sha(prepared),
            '--baseline-execution', str(baseline), '--output', str(OUTPUT),
            '--parent-approval', str(plan_path), '--parent-approval-sha256', digest,
            '--lr', '1e-5', '--max-updates', '25', '--threads', '8']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--phase', choices=['validate', 'train'], required=True)
    args = p.parse_args(); plan, prepared, baseline = validate(args.plan, args.plan_sha256)
    argv = command(args.plan, args.plan_sha256, prepared, baseline)
    if args.phase == 'validate':
        print(json.dumps({'status': 'actual_pilot_prerequisites_verified', 'command': argv})); return
    if OUTPUT.exists():
        raise ValueError('Training attempt already exists; no automatic restart')
    receipt = {'status': 'started', 'plan_sha256': args.plan_sha256,
               'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'command': argv,
               'baseline_scope': 'Pristine checkpoint execution evidence only; earlier full-length draw is not a matched supplementary fragment sample.'}
    marker = RESOURCES/'attempt.json'
    with marker.open('x') as handle:
        json.dump(receipt, handle, indent=2)
    result = subprocess.run(argv)
    receipt.update(returncode=result.returncode, status='training_process_completed' if result.returncode == 0 else 'training_process_failed')
    marker.write_text(json.dumps(receipt, indent=2)+'\n')
    raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()

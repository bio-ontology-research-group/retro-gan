"""Guarded post-failure runtime switch; default is read-only, --apply mutates."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

ORIGINAL = '56938675'
FALLBACK = '56940546'
JOBS = {'56939203': 'retro-rfd3na-pilot', '56939612': 'retro-rfd4-pilot'}
FAILED = {'FAILED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'CANCELLED', 'PREEMPTED'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def accounting(job):
    rows = run('sacct', '-X', '-j', job, '-n', '-P', '--format=JobID,State,ExitCode').splitlines()
    rows = [r.split('|') for r in rows if r.split('|')[0] == job]
    if len(rows) != 1:
        raise ValueError(f'Accounting is not definitive for {job}: {rows}')
    return {'state': rows[0][1].split()[0], 'exit_code': rows[0][2]}


def queued_ids():
    # Query the user queue: completed individual IDs make squeue exit nonzero.
    return set(run('squeue', '-u', 'hohndor', '-h', '-o', '%i').splitlines())


def json_read(p):
    return json.loads(Path(p).read_text())


def replace_preserving(original, staged, preserved, undo):
    """Rollback actions are registered immediately after each successful move."""
    if preserved.exists() or preserved.is_symlink():
        raise FileExistsError(preserved)
    if original.exists() or original.is_symlink():
        original.rename(preserved)
        undo.append((preserved, original))
    staged.rename(original)
    undo.append((original, staged))


def rollback(undo):
    for source, dest in reversed(undo):
        source.rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--include-rf3-gate', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    expected = Path('/ibex/scratch/projects/c2014/retro-gan').resolve()
    if root != expected:
        raise ValueError('Only the reviewed IBEX project is allowed')
    os.chdir(root)
    old_state, new_state = accounting(ORIGINAL), accounting(FALLBACK)
    if old_state['state'] == 'COMPLETED' and old_state['exit_code'] == '0:0':
        print(json.dumps({'action': 'no_switch_original_succeeded', 'original': old_state}))
        return
    if new_state != {'state': 'COMPLETED', 'exit_code': '0:0'}:
        raise ValueError(f'Fallback has not passed: {new_state}')
    jobs = dict(JOBS)
    if args.include_rf3_gate:
        jobs['56940434'] = 'retro-rf3-input'
    job_details = {}
    for job in jobs:
        detail = run('scontrol', 'show', 'job', job, '-o')
        fields = dict(part.split('=', 1) for part in detail.split() if '=' in part)
        if fields.get('JobName') != jobs[job] or fields.get('JobState') != 'PENDING' or f'afterok:{ORIGINAL}' not in fields.get('Dependency', ''):
            raise ValueError(f'Unexpected pending dependency for {job}: {detail}')
        job_details[job] = detail
    for name, atomworks in [('rfd3na', '3.0.2'), ('rfd4', '3.0.4')]:
        prefix = root / f'outputs/envs/{name}-cached-v2'
        for filename, reference in [('pixi.toml', f'{name}-pixi.toml'), ('pixi.lock', f'{name}-pixi.lock')]:
            if sha(prefix / filename) != sha(root / 'configs/environments' / reference):
                raise ValueError(f'Changed environment declaration: {name}/{filename}')
        receipt = json_read(prefix / f'environment-{FALLBACK}.json')
        if receipt['versions']['torch'] != '2.11.0+cu128' or receipt['versions']['atomworks'] != atomworks or receipt['cuda_initialized']:
            raise ValueError(f'CPU import receipt mismatch: {name}')
        if not (prefix / '.pixi/envs/default/bin/python').exists():
            raise ValueError(f'Interpreter missing: {name}')
        if name == 'rfd4' and (receipt['autoencoder_tensor_count'] != 699 or receipt['bundle_sha256'] != '5b549dd61adb2f6c6b5cb95bda13f40f5e31556b4e6c755edc0ca6f011c68fb0'):
            raise ValueError('RFD4 CPU weight verification mismatch')
    for directory, commit in [('foundry-1acc43ad', '1acc43ad5dc5124988a15b0aaa5a4bc5e9082bcb'), ('rfd4-db115afc', 'db115afc6ebd9e00157e22151dda3dea94b8f183')]:
        source = root / 'outputs/tools' / directory
        if run('git', '-C', str(source), 'rev-parse', 'HEAD') != commit or run('git', '-C', str(source), 'status', '--porcelain', '--untracked-files=no'):
            raise ValueError(f'Pinned model source changed: {directory}')
    for name, size in [('rfd3na/rfd3na-1190.ckpt', 2690139762), ('rfd4/model.safetensors', 1742660596)]:
        weight = root / 'checkpoints/joint-codesign' / name
        if weight.stat().st_size != size or weight.stat().st_mode & 0o222:
            raise ValueError(f'Verified read-only checkpoint changed: {name}')
    native_dir = root / f'outputs/joint-rfd3na-cached-preflight-{FALLBACK}' 
    native = json_read(native_dir / 'receipt.json')
    if native['status'] != 'passed' or native['native_polymer_residues'] != {'protein': 80, 'rna': 40} or native['fixed_sequence_atoms'] or native['fixed_coordinate_atoms']:
        raise ValueError('Native CPU gate failed')
    if native['prepared_manifest'] != json_read(root / 'configs/joint_codesign/synthetic_40rna_80protein_v2/manifest.json'):
        raise ValueError('Native input declaration changed')
    if native['checkpoint']['sha256'] != 'e8802fbc008cb4cf5a9a04985a331fb068288bdd9a5fcc6deb0861b09699039a':
        raise ValueError('RFD3 checkpoint verification mismatch')
    for path, digest in {
        'src/retro_gan/models/joint_diffusion.py': '8fc176077de95bbc82a3925330a7caea498cff8c65df71805472bc6e048f111b',
        'src/retro_gan/models/joint_rfd4_run.py': '9fb2d5e01e9ff7c61d84965ff9d03407ed5b1fd5e6efeea79ed51bdce550969d',
    }.items():
        if sha(root / path) != digest:
            raise ValueError(f'Queued runner changed: {path}')
    plan = {'original': old_state, 'fallback': new_state, 'jobs': list(jobs),
            'cpu_receipt_sha256': sha(native_dir / 'receipt.json'),
            'switch_script_sha256': sha(__file__), 'phase': 'validated', 'mutations': []}
    ready = old_state['state'] in FAILED and ORIGINAL not in queued_ids()
    plan['can_apply_now'] = ready
    if not args.apply:
        print(json.dumps(plan, indent=2))
        return
    if not ready:
        raise ValueError('Original installer is not terminal; no paths changed')
    journal_dir = root / f'outputs/runtime-switch-{FALLBACK}'
    journal_dir.mkdir()  # Never overwrite an earlier switch attempt or its journal.
    journal = journal_dir / 'receipt.json'
    def save():
        journal.write_text(json.dumps(plan, indent=2) + '\n')
    save()
    undo = []
    try:
        for name in ['rfd3na', 'rfd4']:
            original = root / f'outputs/envs/{name}'
            if original.is_symlink():
                raise ValueError(f'Unexpected pre-existing alias: {original}')
            staged = journal_dir / f'{name}-alias'
            staged.symlink_to(root / f'outputs/envs/{name}-cached-v2')
            preserved = root / f'outputs/envs/{name}-preserved-{ORIGINAL}'
            replace_preserving(original, staged, preserved, undo)
            plan['mutations'].append({'expected': str(original), 'preserved': str(preserved), 'target': str(original.resolve())})
            save()
        expected_receipt_dir = root / f'outputs/joint-rfd3na-preflight-{ORIGINAL}'
        staged = journal_dir / 'preflight-compatibility'
        shutil.copytree(native_dir, staged)
        (staged / 'compatibility-provenance.json').write_text(json.dumps({'actual_cpu_job': FALLBACK, 'source': str(native_dir), 'original_job_status': old_state, 'byte_identical_receipt_sha256': plan['cpu_receipt_sha256']}, indent=2) + '\n')
        preserved = expected_receipt_dir.with_name(expected_receipt_dir.name + '-preserved-before-switch')
        replace_preserving(expected_receipt_dir, staged, preserved, undo)
        if sha(expected_receipt_dir / 'receipt.json') != plan['cpu_receipt_sha256']:
            raise ValueError('Compatibility receipt copy changed bytes')
    except BaseException as error:
        try:
            rollback(undo)
            plan['phase'] = 'rolled_back_before_scheduler_changes'
        except BaseException as recovery_error:
            plan.update(phase='rollback_requires_review', rollback_error=repr(recovery_error))
        plan['error'] = repr(error)
        save()
        raise
    plan['phase'] = 'filesystem_committed'
    save()
    # Never roll back usable paths after a dependency is released: a job may start.
    # If a scheduler update fails, retain journal and repair remaining dependencies.
    plan['dependency_updates'] = []
    for job in jobs:
        run('scontrol', 'update', f'JobId={job}', f'Dependency=afterok:{FALLBACK}')
        plan['dependency_updates'].append(job)
        save()
    plan['phase'] = 'complete'
    save()
    print(json.dumps(plan, indent=2))


if __name__ == '__main__':
    main()

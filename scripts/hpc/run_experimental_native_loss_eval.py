#!/usr/bin/env python3
"""Bind the portable supplementary evaluator without replacing live repository source."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

MANIFEST = Path('outputs/experimental-rfd4-native-loss-evaluation-v2/manifest.json')
MANIFEST_SHA = '1f01619e9d4935cdd5fe523d55382ee34e995f274d21a7414bb721c488a0e345'
PREPARED = Path('outputs/experimental-rfd4-fragments-v1-prepared')
TRAIN = Path('outputs/experimental-rfd4-fragments-v1-finalized-v4')
OUTPUT = Path('outputs/experimental-rfd4-native-loss-final-v2')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def checked(root, ref):
    path = root / ref['path']
    if path.is_symlink() or sha(path) != ref['sha256']:
        raise ValueError(f'Changed evaluated artifact: {path}')
    return path.resolve()


def runtime(root, source, work):
    manifest = source / 'SHA256SUMS'
    for line in manifest.read_text().splitlines():
        digest, name = line.split('  ', 1)
        verify = checked(source, {'path': name, 'sha256': digest})
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(verify, target)
    for path in [Path('configs'), Path('data'), PREPARED, TRAIN]:
        target = work / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(root / path, target_is_directory=True)
    return dict(os.environ, PYTHONPATH=str(work / 'src'), PYTHONNOUSERSITE='1',
                PYTHONDONTWRITEBYTECODE='1', TMPDIR=str(work), LOCAL_DRIVE_MOUNT=str(work),
                HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['verify-only', 'evaluate'], required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--work', type=Path, required=True)
    args = p.parse_args()
    root = Path.cwd().resolve()
    plan_path = checked(root, {'path': str(args.plan), 'sha256': args.plan_sha256})
    plan = read(plan_path)
    source_manifest = checked(root, plan['source_snapshot_manifest'])
    source = source_manifest.parent
    if checked(root, plan['runtime_launcher']) != Path(__file__).resolve():
        raise ValueError('Evaluation runtime launcher identity changed')
    if plan['evaluation_manifest_sha256'] != MANIFEST_SHA or plan['output'] != str(OUTPUT):
        raise ValueError('Read-only evaluation scope changed')
    if args.phase == 'evaluate':
        if plan['status'] != 'parent_approved_final_experimental_native_loss_evaluation_runtime':
            raise ValueError('Evaluation requires a separately approved runtime')
        selection = checked(root, plan['selection'])
        approval = checked(root, plan['evaluation_approval'])
        final_receipt = root / TRAIN / 'train/training.json'
        if (checked(root, plan['final_training_receipt']) != final_receipt.resolve()
                or Path(read(selection)['selected_training_receipt']).resolve() != final_receipt.resolve()):
            raise ValueError('Native evaluation must bind the checkpoint-200 finalization receipt')
        if (root / OUTPUT).exists():
            raise FileExistsError('Fresh native-loss output required')
        if not os.environ.get('SLURM_JOB_ID'):
            raise ValueError('Evaluation requires the reviewed Slurm allocation')
    work = args.work.resolve()
    work.mkdir()
    env = runtime(root, source, work)
    evaluator = work / 'scripts/evaluate_experimental_rfd4_native_loss.py'
    if args.phase == 'verify-only':
        subprocess.run([sys.executable, '-B', '-c', '''
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts'))
from evaluate_experimental_rfd4_native_loss import load_selection_validator, validate_combined
combined, original, rows = validate_combined(Path(sys.argv[1]), sys.argv[2])
load_selection_validator(combined['selection_validator'])
print('Verified portable evaluation imports, original preparation and cases:',
      [(row['case_id'], row['split']) for row in rows])
''', str(MANIFEST), MANIFEST_SHA], cwd=work, env=env, check=True)
        return

    # Check actual final selection and evaluation approval on CPU before CUDA preflight.
    subprocess.run([sys.executable, '-B', '-c', '''
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd() / 'scripts'))
from evaluate_experimental_rfd4_native_loss import load_selection_validator, validate_combined
manifest, digest, selection, selection_sha, approval, implementation = sys.argv[1:]
combined, original, _ = validate_combined(Path(manifest), digest)
expected = {'status': 'parent_approved_final_experimental_native_loss_evaluation',
            'evaluation_manifest_sha256': digest, 'selection_sha256': selection_sha,
            'implementation_sha256': implementation, 'no_selection_on_evaluation': True}
if any(json.loads(Path(approval).read_text()).get(k) != v for k, v in expected.items()):
    raise ValueError('Final evaluation approval does not bind this selection')
load_selection_validator(combined['selection_validator'])(Path(selection), original.parent, combined['unchanged_release'])
''', str(MANIFEST), MANIFEST_SHA, str(selection), plan['selection']['sha256'], str(approval),
        sha(evaluator)], cwd=work, env=env, check=True)

    driver = work / 'cuda-driver'
    env.update(TRITON_LIBCUDA_PATH=str(driver), XDG_CACHE_HOME=str(work / 'xdg'),
               TORCHINDUCTOR_CACHE_DIR=str(work / 'inductor'), TRITON_CACHE_DIR=str(work / 'triton'),
               OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8')
    preflight = work / 'scripts/hpc/prepare_triton_cuda_driver.py'
    with (work / 'driver-preflight.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(preflight), '--directory', str(driver),
                        '--output', str(work / 'device.json'), '--max-updates', '200'],
                       cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120, check=True)
    gpu = read(work / 'device.json')['GPU_UUID']
    with (work / 'gpu-utilization.csv').open('x') as log:
        monitor = subprocess.Popen(['nvidia-smi', f'--id={gpu}', '--query-gpu=timestamp,uuid,utilization.gpu,memory.used',
                                    '--format=csv', '-l', '2'], stdout=log)
        try:
            subprocess.run([sys.executable, '-B', str(evaluator), 'run', '--manifest', str(MANIFEST),
                            '--manifest-sha256', MANIFEST_SHA, '--selection', str(selection),
                            '--selection-sha256', plan['selection']['sha256'], '--source',
                            str(root / 'outputs/tools/rfd4-db115afc'), '--bundle',
                            str(root / 'checkpoints/joint-codesign/rfd4'), '--parent-approval', str(approval),
                            '--parent-approval-sha256', plan['evaluation_approval']['sha256'], '--output',
                            str(root / OUTPUT), '--threads', '8'], cwd=work, env=env, check=True)
        finally:
            monitor.terminate()
            monitor.wait(timeout=5)


if __name__ == '__main__':
    main()

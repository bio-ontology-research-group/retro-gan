#!/usr/bin/env python3
"""Supervise one approved training continuation and two fixed pristine draws."""
import argparse
import csv
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from run_experimental_rfd4_continuation import PACKED_RECOVERY_RUN as RUN, checked, command, packed_attempts, sha, validate

PLAN_SHA = '766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259'
INPUT_ID = 'rfd4-306protein-38rna'
INPUT_RECEIPT_SHA = 'c378aa2d118464e7c706e74189aad55488c82c06f22766d19786658e95c08c47'
GEN_OUTPUT = Path('outputs/experimental-generation-draws-packed-v4')
SHORT_TMP_ROOT = Path('/mnt/data/u/hohndor/rg-t')
GENERATION_INVARIANCE = Path('src/retro_gan/models/joint_rfd4_invariance.py')
GENERATION_INVARIANCE_SHA = '54d40c9a058083159b4acbb7225032be23c00ad0bd984e9624ecaa90a64dda65'
WALL_SECONDS = 600
STARTUP_SECONDS = 120
CHECKPOINT_GRACE_SECONDS = 30


def read(path):
    return json.loads(path.read_text())


def attempt_path(attempt):
    return GEN_OUTPUT / hashlib.sha256(attempt.encode()).hexdigest()[:20]


def verify_generation(plan, *, pending=False):
    refs = plan['refs']
    plan_path = checked(refs['generation_plan'])
    activation_path = checked(refs['generation_activation'])
    activation = read(activation_path)
    if (sha(plan_path) != PLAN_SHA or activation['generation_plan_sha256'] != PLAN_SHA
            or activation['study_id'] != 'experimental_fragments_v1'
            or activation['status'] != ('pending_parent_approval' if pending else 'parent_approved_supplementary_generation')
            or activation['approved_models'] != ['pristine_RFD4']
            or activation['approved_attempt_ids'] != packed_attempts(plan)
            or activation.get('selection_binding') is not None
            or Path(activation['output_root']) != GEN_OUTPUT):
        raise ValueError('Packed generation must activate only the two planned pristine draws')
    task = activation['prepared_inputs'][INPUT_ID]
    receipt_path = checked(task['receipt'])
    receipt = read(receipt_path)
    if (sha(receipt_path) != INPUT_RECEIPT_SHA or receipt['status'] != 'passed'
            or receipt['input_sha256'] != sha(Path(task['prepared']) / 'input.cif')):
        raise ValueError('Passed CPU preparation changed')
    backend = activation['backends']['rfd4']
    if (backend['source'] != 'outputs/tools/rfd4-db115afc'
            or backend['bundle'] != 'checkpoints/joint-codesign/rfd4'
            or backend['minimum_GPU_bytes'] != 140_000_000_000
            or activation['sampling'] != {'RFD4_steps': 60, 'RFD4_network_passes': 180,
                                         'RFD3NA_steps': 200, 'samples': 1, 'low_memory_mode': False}):
        raise ValueError('Packed pristine backend or sampling budget changed')
    snapshot = Path(backend['source_snapshot']).resolve()
    if snapshot != checked(refs['generation_source_manifest']).resolve().parent:
        raise ValueError('Generation snapshot changed')
    manifest = checked(refs['generation_source_manifest'])
    pinned = [checked(entry).resolve() for entry in backend['pinned_files']]
    expected = []
    for line in manifest.read_text().splitlines():
        checksum, relative = line.split('  ', 1)
        expected.append(checked({'path': str(snapshot / relative), 'sha256': checksum}).resolve())
    if set(pinned) != set(expected):
        raise ValueError('Generation activation must bind the full source snapshot')
    if (snapshot / GENERATION_INVARIANCE not in pinned
            or sha(snapshot / GENERATION_INVARIANCE) != GENERATION_INVARIANCE_SHA):
        raise ValueError('Pristine native runtime invariance dependency is not pinned')
    runner = snapshot / 'scripts/run_experimental_generation.py'
    if runner != checked(refs['generation_runner']).resolve():
        raise ValueError('Generation runner changed')
    return snapshot, runner, plan_path, activation_path


def verify_native_imports(plan, generation, *, pending=False):
    """CPU-only release import check, including imports deferred until native execution."""
    source = Path('outputs/tools/rfd4-db115afc').resolve()
    train_snapshot = checked(plan['refs']['source_manifest']).resolve().parent
    gen_snapshot, runner, generation_plan, activation = generation
    common_env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1',
                      PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if 'worker_probe' in plan['refs']:
        probe = read(checked(plan['refs']['worker_probe']))
        if (probe.get('status') != 'cpu_preflight_passed_pending_separate_gpu_authorization'
                or probe.get('allocated_GPU_count') != 0
                or probe.get('real_two_worker_tensor_transfer_passed') is not True):
            raise ValueError('Verified two-worker short-TMPDIR probe required')
        print('Reusing verified two-worker tensor DataLoader probe for identical worker paths')
    else:
        SHORT_TMP_ROOT.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='q', dir=SHORT_TMP_ROOT) as test_root:
            directory = short_tmp(Path(test_root) / 'p')
            subprocess.run([sys.executable, '-B', '-c', '''
import os
import tempfile
import torch
from torch.utils.data import DataLoader, TensorDataset

assert tempfile.gettempdir() == os.environ['TMPDIR']
dataset = TensorDataset(torch.arange(16))
loader = DataLoader(dataset, batch_size=2, num_workers=2, timeout=10)
assert torch.equal(torch.cat([value for (value,) in loader]), torch.arange(16))
print('Packed two-worker tensor DataLoader passed with short TMPDIR and CUDA hidden')
'''], env=dict(common_env, TMPDIR=str(directory)), timeout=45, check=True)
    subprocess.run([sys.executable, '-B', '-c', '''
import inspect
import sys
from pathlib import Path

from omegaconf import OmegaConf
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from rfproteina.proteina import Proteina
from rfproteina.utils.lora import add_lora_adapter, save_lora_adapter, load_lora_adapter
from rfproteina.nn.modules.pair_bias_attn import sdpa_training_context
from retro_gan.models import experimental_rfd4_training, joint_rfd4_training

snapshot, source = map(Path, sys.argv[1:])
for module in (experimental_rfd4_training, joint_rfd4_training):
    assert Path(module.__file__).resolve().is_relative_to(snapshot)
for member in (Proteina, add_lora_adapter, save_lora_adapter, load_lora_adapter, sdpa_training_context):
    imported_from = Path(inspect.getfile(inspect.unwrap(member))).resolve()
    if not imported_from.is_relative_to(source):
        raise ValueError(f'{member.__name__} imported from {imported_from}, outside native release')
print('Packed native training imports verified without CUDA')
''', str(train_snapshot), str(source)],
                   env=dict(common_env, PYTHONPATH=str(train_snapshot / 'src')), check=True)
    subprocess.run([sys.executable, '-B', '-c', '''
import inspect
import sys
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from rfproteina.proteina import Proteina
from rfproteina.generate import run_generation
from retro_gan.models.joint_rfd4_invariance import assert_free_conditions

runner, plan, activation, source = map(Path, sys.argv[1:5])
snapshot = runner.parent.parent
assert Path(inspect.getfile(assert_free_conditions)).resolve().is_relative_to(snapshot)
for member in (Proteina, run_generation):
    imported_from = Path(inspect.getfile(inspect.unwrap(member))).resolve()
    if not imported_from.is_relative_to(source):
        raise ValueError(f'{member.__name__} imported from {imported_from}, outside native release')
sys.path.insert(0, str(runner.parent))
from run_experimental_generation import read, validate_activation, validate_plan
approved = read(activation)
rows = {item['attempt_id']: item for item in validate_plan(read(plan))['native_calls']}
for attempt in approved['approved_attempt_ids']:
    row = rows[attempt]
    assert row['generator'] == 'pristine_RFD4'
    if sys.argv[5] == 'reviewed':
        validate_activation(approved, plan, row)
print('Packed pristine native imports and both fixed plan rows verified without CUDA')
''', str(runner), str(generation_plan), str(activation), str(source), 'pending' if pending else 'reviewed'],
                   env=dict(common_env, PYTHONPATH=str(gen_snapshot / 'src')), check=True)


def latest_checkpoint(train, initial, initial_update):
    for path in sorted(train.glob('checkpoint-[0-9][0-9][0-9][0-9]/receipt.json'), reverse=True):
        state = path.with_name('state.pt')
        try:
            receipt = read(path)
            update = int(path.parent.name.rsplit('-', 1)[1])
            if (receipt['update'] == update and receipt['resume_supported'] is True
                    and update in range(initial_update, 201, 25) and sha(state) == receipt['state_sha256']):
                return path, update
        except (OSError, ValueError, KeyError):
            continue
    return initial, initial_update


def utilization_low(samples):
    return (len(samples) >= 10 and all(value < 75 for value in samples[-10:])) or (
        len(samples) >= 15 and sum(samples[-15:]) < 75 * 15)


def affinity(cpus):
    return ['taskset', '--cpu-list', ','.join(map(str, cpus))]


def short_tmp(path):
    if not path.is_absolute() or len(os.fsencode(path)) > 45:
        raise ValueError('Packed worker TMPDIR exceeds the native multiprocessing socket budget')
    path.mkdir(mode=0o700, parents=True)
    return path


def environment(name, threads, snapshot, scratch, driver, tempdir):
    root = scratch / name
    root.mkdir()
    env = dict(os.environ, PYTHONPATH=str(snapshot / 'src'), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TMPDIR=str(tempdir),
               LOCAL_DRIVE_MOUNT=str(root), XDG_CACHE_HOME=str(root / 'xdg'),
               TORCH_HOME=str(root / 'torch'), TORCHINDUCTOR_CACHE_DIR=str(root / 'inductor'),
               TRITON_CACHE_DIR=str(root / 'triton'), TRITON_LIBCUDA_PATH=str(driver),
               CUDA_CACHE_PATH=str(root / 'cuda'), HF_HOME=str(root / 'huggingface'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='offline')
    return env


def event(label, **data):
    with (RUN / 'events.jsonl').open('a') as handle:
        print(json.dumps({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                          'event': label, **data}), file=handle)


def launch(name, argv, env, cpus):
    with (RUN / f'{name}.log').open('x') as log:
        process = subprocess.Popen(affinity(cpus) + argv, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    event('process_started', role=name, pid=process.pid, cpus=cpus)
    return process


def terminate(processes):
    for process in processes:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 3
    for process in processes:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def simulation_state(attempt):
    runtime = attempt_path(attempt) / 'run/resolved_runtime.json'
    try:
        record = read(runtime)
        if 'cuda_peak_allocated_bytes' in record:
            return 'finished'
        if record['full_simulation_calls'] == 1:
            return 'active'
    except (OSError, ValueError, KeyError):
        pass
    return 'starting'


def gpu_rows(path, uuid):
    with path.open(newline='') as handle:
        for row in csv.reader(handle, skipinitialspace=True):
            if len(row) == 4 and row[1] == uuid and row[2].endswith(' %') and row[3].endswith(' MiB'):
                yield row[0], int(row[2].split()[0])


def supervise(plan, plan_path, plan_digest, resume, generation):
    snapshot, runner, generation_plan, activation = generation
    attempts = packed_attempts(plan)
    refs = plan['refs']
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 16 or os.environ.get('SLURM_CPUS_PER_TASK') != '16':
        raise ValueError('Expected sixteen bound Slurm CPUs')
    if any(attempt_path(attempt).exists() for attempt in packed_attempts(plan)):
        raise FileExistsError('A fixed pristine draw already has an attempt directory')
    GEN_OUTPUT.mkdir(exist_ok=True)
    RUN.mkdir()
    scratch = Path('work/experimental-fragments/packed').resolve() / os.environ['SLURM_JOB_ID']
    scratch.mkdir(parents=True)
    temporary = SHORT_TMP_ROOT / os.environ['SLURM_JOB_ID']
    temporary.mkdir(mode=0o700)
    driver = scratch / 'cuda-driver'
    train_env = environment('train', 8, checked(refs['source_manifest']).resolve().parent,
                            scratch, driver, short_tmp(temporary / 't'))
    gen_env = environment('pristine', 4, snapshot, scratch, driver, short_tmp(temporary / 'p'))
    os.sched_setaffinity(0, cpus[14:])
    started = time.monotonic()
    preflight_log = RUN / 'driver-preflight.log'
    with preflight_log.open('x') as log:
        subprocess.run([sys.executable, str(checked(refs['driver_preflight'])), '--directory', str(driver),
                        '--output', str((RUN / 'device.json').resolve()), '--max-updates', '200'],
                       env=train_env, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=STARTUP_SECONDS)
    device = read(RUN / 'device.json')
    uuid = device['GPU_UUID']
    if device['GPU_name'] != plan['gpu_name'] or preflight_log.read_text().splitlines()[-1] != uuid:
        raise ValueError('Continuation must preserve pilot GPU model and allocation identity')
    event('driver_verified', uuid=uuid, model=device['GPU_name'])

    def draw(index):
        return launch(f'pristine-{index + 1}', [sys.executable, str(runner), '--plan', str(generation_plan),
                      '--activation', str(activation), '--attempt-id', attempts[index]], gen_env, cpus[8:14])

    processes = []
    reason = 'supervisor_error'
    exit_codes = {}
    seen_samples = 0
    active_samples = []
    overlap_samples = []
    initial_update = plan['resume_update']
    updates = initial_update
    simulation = 'starting'
    index = 0
    stop_at = None
    target_checkpoint = initial_update
    gpu_log = RUN / 'gpu-utilization.csv'
    try:
        with gpu_log.open('x') as handle:
            telemetry = subprocess.Popen(
                ['nvidia-smi', f'--id={uuid}', '--query-gpu=timestamp,uuid,utilization.gpu,memory.used',
                 '--format=csv', '-l', '2'], stdout=handle, start_new_session=True)
        processes.append(telemetry)
        training = launch('training', command(plan, plan_path, plan_digest, resume), train_env, cpus[:8])
        processes.append(training)
        inference = draw(index)
        processes.append(inference)
        train_launch = draw_launch = time.monotonic()
        last_sample = train_launch
        train_noted = draw_noted = False
        while True:
            now = time.monotonic()
            with (RUN / 'training.log').open() as handle:
                for line in handle:
                    if line.startswith('{"update": ') and line.endswith('\n'):
                        update = json.loads(line)['update']
                        if update > updates:
                            updates = update
                            event('training_update', update=updates)
            train_status = training.poll()
            draw_status = inference.poll()
            if not train_noted and train_status is not None:
                train_noted = True
                exit_codes['training'] = train_status
                event('process_exited', role='training', code=train_status)
            state = simulation_state(attempts[index])
            if simulation == 'starting' and state != 'starting':
                event('full_simulation_observed', attempt_id=attempts[index])
            if simulation != 'finished' and state == 'finished':
                event('native_generation_finished', attempt_id=attempts[index])
            if state != 'starting':
                simulation = state
            if not draw_noted and draw_status is not None:
                draw_noted = True
                attempt = attempts[index]
                path = attempt_path(attempt) / 'attempt.json'
                valid = path.is_file() and read(path).get('valid') is True
                exit_codes[attempt] = draw_status
                event('process_exited', role='pristine', attempt_id=attempt, code=draw_status, valid=valid)
                if not valid or draw_status:
                    reason = 'pristine_attempt_failed'
                    break
                if index + 1 < len(attempts) and stop_at is None:
                    index += 1
                    simulation = 'starting'
                    draw_noted = False
                    inference = draw(index)
                    processes.append(inference)
                    draw_launch = time.monotonic()
                    draw_status = None
            if train_status not in (None, 0):
                reason = 'training_failed'
                break
            if train_noted and draw_noted:
                reason = 'completed' if stop_at is None else 'persistent_low_utilization'
                break
            if telemetry.poll() is not None or now - started >= WALL_SECONDS - 20:
                reason = 'telemetry_failed' if telemetry.poll() is not None else 'wall_budget'
                break
            if ((updates == initial_update and train_status is None and now - train_launch >= STARTUP_SECONDS)
                    or (simulation == 'starting' and draw_status is None and now - draw_launch >= STARTUP_SECONDS)):
                reason = 'startup_budget'
                break
            samples = list(gpu_rows(gpu_log, uuid))
            new_samples = samples[seen_samples:]
            seen_samples = len(samples)
            if new_samples:
                last_sample = now
            elif now - last_sample > 10:
                reason = 'telemetry_stalled'
                break
            training_active = updates > initial_update and train_status is None
            generation_active = simulation == 'active' and draw_status is None
            if training_active or generation_active:
                active_samples.extend(sample for _, sample in new_samples)
                if training_active and generation_active:
                    overlap_samples.extend(sample for _, sample in new_samples)
                for timestamp, sample in new_samples:
                    event('gpu_sample_observed', utilization_pct=sample,
                          device_timestamp=timestamp, training_active=training_active,
                          generation_active=generation_active)
            elif new_samples:
                active_samples.clear()
            if stop_at is None and utilization_low(active_samples):
                target_checkpoint = latest_checkpoint(RUN / 'train', resume, initial_update)[1]
                stop_at = now + CHECKPOINT_GRACE_SECONDS
                event('persistent_low_utilization', checkpoint_at_trigger=target_checkpoint)
            if stop_at is not None and (now >= stop_at or train_status is not None
                                        or latest_checkpoint(RUN / 'train', resume, initial_update)[1] > target_checkpoint):
                reason = 'persistent_low_utilization'
                break
            time.sleep(0.25)
    finally:
        terminate(processes)
        checkpoint, update = latest_checkpoint(RUN / 'train', resume, initial_update)
        result = {'status': reason, 'plan_sha256': plan_digest, 'gpu_uuid': uuid,
                  'planned_attempt_ids': attempts, 'process_exit_codes': exit_codes,
                  'observed_overlap_gpu_samples_pct': overlap_samples,
                  'latest_verified_checkpoint': str(checkpoint), 'latest_verified_update': update,
                  'checkpoint_receipt_sha256': sha(checkpoint)}
        (RUN / 'packed-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if reason == 'completed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--validate-only', action='store_true')
    mode.add_argument('--check-imports', action='store_true')
    args = parser.parse_args()
    plan = read(checked({'path': str(args.plan), 'sha256': args.plan_sha256}))
    if plan.get('packed_recovery_of_job_id') is None:
        raise ValueError('Fresh packed paths are reserved for the reviewed startup recovery')
    if plan['resources'] != {'GPU_family': 'H200', 'minimum_GPU_bytes': 140_000_000_000,
                             'GPU_count': 1, 'CPUs': 16, 'host_memory_GiB': 64, 'wall_minutes': 10}:
        raise ValueError('Packed allocation resource bounds changed')
    if checked(plan['refs']['packed_supervisor']).resolve() != Path(__file__).resolve():
        raise ValueError('Packed supervisor identity differs')
    if args.check_imports:
        if plan['status'] != 'pending_parent_approval' or plan['gpu_continuation_authorized'] is not False:
            raise ValueError('Import rehearsal requires the pending proposal')
        verify_native_imports(plan, verify_generation(plan, pending=True), pending=True)
        return 0
    resume = validate(plan, packed=True)
    generation = verify_generation(plan)
    if args.validate_only:
        if RUN.exists() or any(attempt_path(attempt).exists() for attempt in packed_attempts(plan)):
            raise FileExistsError('Fresh packed retry outputs required')
        verify_native_imports(plan, generation)
        print(json.dumps({'status': 'packed_bindings_verified', 'attempt_ids': packed_attempts(plan),
                          'training_command': command(plan, args.plan, args.plan_sha256, resume)}))
        return 0

    def handle_signal(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_signal)
    return supervise(plan, args.plan, args.plan_sha256, resume, generation)


if __name__ == '__main__':
    raise SystemExit(main())

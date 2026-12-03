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
import time

from run_experimental_rfd4_continuation import PACKED_ATTEMPTS, RUN, checked, command, sha, validate

PLAN_SHA = '766989f49b75a29699a956ad635a2e2b4607da2c25b323b53dcd30e6f16c2259'
INPUT_ID = 'rfd4-306protein-38rna'
INPUT_RECEIPT_SHA = 'c378aa2d118464e7c706e74189aad55488c82c06f22766d19786658e95c08c47'
GEN_OUTPUT = Path('outputs/experimental-generation-draws-v1')
WALL_SECONDS = 600
STARTUP_SECONDS = 120
CHECKPOINT_GRACE_SECONDS = 30


def read(path):
    return json.loads(path.read_text())


def attempt_path(attempt):
    return GEN_OUTPUT / hashlib.sha256(attempt.encode()).hexdigest()[:20]


def verify_generation(plan):
    refs = plan['refs']
    plan_path = checked(refs['generation_plan'])
    activation_path = checked(refs['generation_activation'])
    activation = read(activation_path)
    if (sha(plan_path) != PLAN_SHA or activation['generation_plan_sha256'] != PLAN_SHA
            or activation['study_id'] != 'experimental_fragments_v1'
            or activation['status'] != 'parent_approved_supplementary_generation'
            or activation['approved_models'] != ['pristine_RFD4']
            or activation['approved_attempt_ids'] != PACKED_ATTEMPTS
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
    runner = snapshot / 'scripts/run_experimental_generation.py'
    if runner != checked(refs['generation_runner']).resolve():
        raise ValueError('Generation runner changed')
    return snapshot, runner, plan_path, activation_path


def latest_checkpoint(train, initial):
    for path in sorted(train.glob('checkpoint-[0-9][0-9][0-9][0-9]/receipt.json'), reverse=True):
        state = path.with_name('state.pt')
        try:
            receipt = read(path)
            update = int(path.parent.name.rsplit('-', 1)[1])
            if (receipt['update'] == update and receipt['resume_supported'] is True
                    and update in range(25, 201, 25) and sha(state) == receipt['state_sha256']):
                return path, update
        except (OSError, ValueError, KeyError):
            continue
    return initial, 25


def utilization_low(samples):
    return (len(samples) >= 10 and all(value < 75 for value in samples[-10:])) or (
        len(samples) >= 15 and sum(samples[-15:]) < 75 * 15)


def affinity(cpus):
    return ['taskset', '--cpu-list', ','.join(map(str, cpus))]


def environment(name, threads, snapshot, scratch, driver):
    root = scratch / name
    root.mkdir()
    env = dict(os.environ, PYTHONPATH=str(snapshot / 'src'), PYTHONNOUSERSITE='1',
               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1', OMP_NUM_THREADS=str(threads),
               OPENBLAS_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads), TMPDIR=str(root),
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
    refs = plan['refs']
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 16 or os.environ.get('SLURM_CPUS_PER_TASK') != '16':
        raise ValueError('Expected sixteen bound Slurm CPUs')
    if any(attempt_path(attempt).exists() for attempt in PACKED_ATTEMPTS):
        raise FileExistsError('A fixed pristine draw already has an attempt directory')
    GEN_OUTPUT.mkdir(exist_ok=True)
    RUN.mkdir()
    scratch = Path('work/experimental-fragments/packed').resolve() / os.environ['SLURM_JOB_ID']
    scratch.mkdir(parents=True)
    driver = scratch / 'cuda-driver'
    train_env = environment('train', 8, checked(refs['source_manifest']).resolve().parent, scratch, driver)
    gen_env = environment('pristine', 4, snapshot, scratch, driver)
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
                      '--activation', str(activation), '--attempt-id', PACKED_ATTEMPTS[index]], gen_env, cpus[8:14])

    processes = []
    reason = 'supervisor_error'
    exit_codes = {}
    seen_samples = 0
    active_samples = []
    overlap_samples = []
    updates = 25
    simulation = 'starting'
    index = 0
    stop_at = None
    target_checkpoint = 25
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
            state = simulation_state(PACKED_ATTEMPTS[index])
            if simulation == 'starting' and state != 'starting':
                event('full_simulation_observed', attempt_id=PACKED_ATTEMPTS[index])
            if simulation != 'finished' and state == 'finished':
                event('native_generation_finished', attempt_id=PACKED_ATTEMPTS[index])
            if state != 'starting':
                simulation = state
            if not draw_noted and draw_status is not None:
                draw_noted = True
                attempt = PACKED_ATTEMPTS[index]
                path = attempt_path(attempt) / 'attempt.json'
                valid = path.is_file() and read(path).get('valid') is True
                exit_codes[attempt] = draw_status
                event('process_exited', role='pristine', attempt_id=attempt, code=draw_status, valid=valid)
                if not valid or draw_status:
                    reason = 'pristine_attempt_failed'
                    break
                if index + 1 < len(PACKED_ATTEMPTS) and stop_at is None:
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
            if ((updates == 25 and train_status is None and now - train_launch >= STARTUP_SECONDS)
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
            training_active = updates > 25 and train_status is None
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
                target_checkpoint = latest_checkpoint(RUN / 'train', resume)[1]
                stop_at = now + CHECKPOINT_GRACE_SECONDS
                event('persistent_low_utilization', checkpoint_at_trigger=target_checkpoint)
            if stop_at is not None and (now >= stop_at or train_status is not None
                                        or latest_checkpoint(RUN / 'train', resume)[1] > target_checkpoint):
                reason = 'persistent_low_utilization'
                break
            time.sleep(0.25)
    finally:
        terminate(processes)
        checkpoint, update = latest_checkpoint(RUN / 'train', resume)
        result = {'status': reason, 'plan_sha256': plan_digest, 'gpu_uuid': uuid,
                  'planned_attempt_ids': PACKED_ATTEMPTS, 'process_exit_codes': exit_codes,
                  'observed_overlap_gpu_samples_pct': overlap_samples,
                  'latest_verified_checkpoint': str(checkpoint), 'latest_verified_update': update,
                  'checkpoint_receipt_sha256': sha(checkpoint)}
        (RUN / 'packed-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if reason == 'completed' else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    plan = read(checked({'path': str(args.plan), 'sha256': args.plan_sha256}))
    resume = validate(plan, packed=True)
    if plan['resources'] != {'GPU_family': 'H200', 'minimum_GPU_bytes': 140_000_000_000,
                             'GPU_count': 1, 'CPUs': 16, 'host_memory_GiB': 64, 'wall_minutes': 10}:
        raise ValueError('Packed allocation resource bounds changed')
    if checked(plan['refs']['packed_supervisor']).resolve() != Path(__file__).resolve():
        raise ValueError('Packed supervisor identity differs')
    generation = verify_generation(plan)
    if args.validate_only:
        print(json.dumps({'status': 'packed_bindings_verified', 'attempt_ids': PACKED_ATTEMPTS,
                          'training_command': command(plan, args.plan, args.plan_sha256, resume)}))
        return 0

    def handle_signal(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_signal)
    return supervise(plan, args.plan, args.plan_sha256, resume, generation)


if __name__ == '__main__':
    raise SystemExit(main())

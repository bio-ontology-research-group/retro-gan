#!/usr/bin/env python3
"""Run final adapter native reload alongside two distinct approved pristine draws."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_experimental_rfd4_continuation import checked
from run_experimental_rfd4_packed import affinity, environment, gpu_rows, short_tmp, terminate, utilization_low

ATTEMPTS = [f'experimental_fragments_v1:pristine_RFD4:Eco8:joint:{seed}' for seed in (17, 23)]
GEN_OUTPUT = Path('outputs/experimental-generation-rfd4-remaining-v1')
CPU_OUTPUT = Path('outputs/experimental-rfd4-fragments-v1-finalization-cpu-v4')
FINAL_OUTPUT = Path('outputs/experimental-rfd4-fragments-v1-finalized-v4')


def read(path):
    return json.loads(path.read_text())


def attempt_path(attempt):
    return GEN_OUTPUT / hashlib.sha256(attempt.encode()).hexdigest()[:20]


def bindings(plan):
    refs = plan['refs']
    for ref in refs.values():
        checked(ref)
    if checked(refs['supervisor']).resolve() != Path(__file__).resolve():
        raise ValueError('Packed reload supervisor changed')
    if checked(refs['packed_helpers']).resolve() != Path(sys.modules['run_experimental_rfd4_packed'].__file__).resolve():
        raise ValueError('Packed control helpers changed')
    if checked(refs['continuation_helpers']).resolve() != Path(sys.modules['run_experimental_rfd4_continuation'].__file__).resolve():
        raise ValueError('Packed binding helpers changed')
    export = checked(refs['cpu_export'])
    approval = read(checked(refs['reload_approval']))
    cpu_plan = read(checked(refs['cpu_plan']))
    activation = read(checked(refs['generation_activation']))
    if (plan['status'] != 'parent_approved_packed_checkpoint200_native_reload'
            or export != CPU_OUTPUT / 'export.json'
            or approval != {'status': 'parent_approved_checkpoint200_native_reload_only',
                            'plan_sha256': refs['cpu_plan']['sha256'],
                            'cpu_export_sha256': refs['cpu_export']['sha256'],
                            'checkpoint_receipt_sha256': cpu_plan['refs']['checkpoint_receipt']['sha256'],
                            'optimizer_updates_allowed': 0, 'generation_calls_allowed': 0}
            or activation['status'] != 'parent_approved_supplementary_generation'
            or activation['approved_models'] != ['pristine_RFD4']
            or activation['approved_attempt_ids'] != ATTEMPTS
            or activation.get('selection_binding') is not None
            or Path(activation['output_root']) != GEN_OUTPUT
            or activation['generation_plan_sha256'] != refs['generation_plan']['sha256']):
        raise ValueError('Packed reload requires exact approved checkpoint and two fixed pristine draws')
    if FINAL_OUTPUT.exists() or any(attempt_path(a).exists() for a in ATTEMPTS):
        raise FileExistsError('Final reload or pristine attempt output already exists')
    for item in activation['backends']['rfd4']['pinned_files']:
        checked(item)
    return cpu_plan, activation


def phase(attempt):
    rt = attempt_path(attempt) / 'run/resolved_runtime.json'
    try:
        status = read(rt)
    except (OSError, ValueError):
        return 'startup'
    if 'cuda_peak_allocated_bytes' in status:
        return 'finished'
    return 'sampling' if status.get('full_simulation_calls') == 1 else 'startup'


def run(plan, cpu_plan, activation):
    start = time.monotonic()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 16 or os.environ.get('SLURM_CPUS_PER_TASK') != '16':
        raise ValueError('Expected sixteen Slurm-bound CPU slots')
    work = Path('work/experimental-fragments/packed-reload').resolve() / os.environ['SLURM_JOB_ID']
    work.mkdir(parents=True)
    temporary = Path('/mnt/data/u/hohndor/rg-t') / os.environ['SLURM_JOB_ID']
    temporary.mkdir(mode=0o700)
    driver = work / 'cuda-driver'
    refs = plan['refs']
    native_snapshot = checked(cpu_plan['refs']['source_manifest']).resolve().parent
    generation_snapshot = Path(activation['backends']['rfd4']['source_snapshot']).resolve()
    GEN_OUTPUT.mkdir(exist_ok=True)
    reload_env = environment('reload', 8, native_snapshot, work, driver, short_tmp(temporary / 'r'))
    gen_envs = [environment(f'pristine-{seed}', 1, generation_snapshot, work, driver, short_tmp(temporary / str(seed)))
                for seed in (17, 23)]
    os.sched_setaffinity(0, cpus[14:])
    with (work / 'driver-preflight.log').open('x') as log:
        subprocess.run([sys.executable, '-B', str(checked(cpu_plan['refs']['driver_preflight'])),
                        '--directory', str(driver), '--output', str(work / 'device.json'), '--max-updates', '200'],
                       env=reload_env, stdout=log, stderr=subprocess.STDOUT, timeout=90, check=True)
    uuid = read(work / 'device.json')['GPU_UUID']
    reload = [sys.executable, '-B', str(checked(cpu_plan['refs']['finalizer'])), '--phase', 'reload',
              '--plan', refs['cpu_plan']['path'], '--plan-sha256', refs['cpu_plan']['sha256'],
              '--cpu-export-sha256', refs['cpu_export']['sha256'], '--reload-approval', refs['reload_approval']['path'],
              '--reload-approval-sha256', refs['reload_approval']['sha256']]
    jobs = [('reload', reload, reload_env, cpus[:8])]
    runner = generation_snapshot / 'scripts/run_experimental_generation.py'
    for index, attempt in enumerate(ATTEMPTS):
        argv = [sys.executable, '-B', str(runner), '--plan', refs['generation_plan']['path'],
                '--activation', refs['generation_activation']['path'], '--attempt-id', attempt]
        jobs.append((attempt, argv, gen_envs[index], cpus[8 + 3 * index:11 + 3 * index]))

    all_processes = []
    children = {}
    samples = []
    seen = 0
    reason = 'supervisor_error'
    telemetry = work / 'gpu-utilization.csv'
    try:
        with telemetry.open('x') as log:
            monitor = subprocess.Popen(['nvidia-smi', f'--id={uuid}',
                '--query-gpu=timestamp,uuid,utilization.gpu,memory.used', '--format=csv', '-l', '2'],
                stdout=log, start_new_session=True)
        all_processes.append(monitor)
        for index, (role, argv, env, slots) in enumerate(jobs):
            with (work / f'child-{index}.log').open('x') as log:
                child = subprocess.Popen(affinity(slots) + argv, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            all_processes.append(child)
            children[role] = child
        active_since = None
        last_telemetry = time.monotonic()
        with (work / 'phase-samples.jsonl').open('x') as phase_log:
            while any(child.poll() is None for child in children.values()):
                now = time.monotonic()
                if monitor.poll() is not None or now - last_telemetry > 10:
                    reason = 'telemetry_failed'
                    break
                if now - start >= 220:
                    reason = 'bounded_wall_budget'
                    break
                phases = {a: phase(a) for a in ATTEMPTS}
                reload_validated = (FINAL_OUTPUT / 'train/reload_validation.json').is_file()
                if active_since is None and any(value != 'startup' for value in phases.values()):
                    active_since = now
                observed = list(gpu_rows(telemetry, uuid))
                if len(observed) > seen:
                    last_telemetry = now
                for timestamp, sample in observed[seen:]:
                    print(json.dumps({'timestamp': timestamp, 'utilization_pct': sample, 'generation': phases,
                                      'reload_process_running': children['reload'].poll() is None,
                                      'reload_validation_written': reload_validated}), file=phase_log, flush=True)
                    if active_since is not None:
                        samples.append(sample)
                seen = len(observed)
                scientific_done = reload_validated and all(value == 'finished' for value in phases.values())
                if not scientific_done and utilization_low(samples):
                    reason = 'persistent_low_utilization'
                    break
                time.sleep(0.25)
            else:
                reason = 'finished'
    finally:
        terminate(all_processes)
        outcomes = {attempt: (attempt_path(attempt) / 'attempt.json') for attempt in ATTEMPTS}
        valid = {attempt: path.is_file() and read(path).get('valid') is True for attempt, path in outcomes.items()}
        result = {'status': reason, 'gpu_uuid': uuid, 'process_exit_codes': {k: p.returncode for k, p in children.items()},
                  'pristine_valid': valid, 'reload_completed': (FINAL_OUTPUT / 'train/experimental_training.json').is_file(),
                  'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (work / 'packed-reload-result.json').write_text(json.dumps(result, indent=2) + '\n')
    return 0 if reason == 'finished' and result['reload_completed'] and all(valid.values()) and all(
        code == 0 for code in result['process_exit_codes'].values()) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    plan = read(checked({'path': str(args.plan), 'sha256': args.plan_sha256}))
    cpu_plan, activation = bindings(plan)
    if args.validate_only:
        print(json.dumps({'status': 'packed_reload_bindings_verified', 'attempt_ids': ATTEMPTS}))
        return 0

    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    return run(plan, cpu_plan, activation)


if __name__ == '__main__':
    raise SystemExit(main())

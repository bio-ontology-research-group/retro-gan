#!/usr/bin/env python3
"""One parent-approved environment retry through the unchanged pilot dispatcher."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

DISPATCHER_SHA = '363ac14e78c37b2aaad681b39587642297184edd1ada87fb134b9e95fd422fb1'
RUN = Path('outputs/experimental-rfd4-fragments-v1-train-retained-v3')


def checked(ref):
    path = Path(ref['path'])
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != ref['sha256']:
        raise ValueError('Changed retry evidence: ' + str(path))
    return path


def validate_retry(plan, phase):
    refs = plan['refs']
    if plan['output'] != str(RUN/'train') or refs['dispatcher']['sha256'] != DISPATCHER_SHA:
        raise ValueError('Retry must preserve dispatcher and use its fresh fixed output')
    if checked(refs['retry_dispatcher']).resolve() != Path(__file__).resolve():
        raise ValueError('Retry wrapper identity differs')
    checked(refs['driver_preflight']); checked(refs['runtime_entrypoint'])
    failure = json.loads(checked(refs['prior_failure_parent_review']).read_text())
    if (failure.get('status') != 'parent_verified_startup_failure'
            or failure.get('job_id') != '434897' or failure.get('optimizer_updates') != 0):
        raise ValueError('Only the reviewed pre-optimizer startup failure may be retried')
    if phase == 'train':
        device = json.loads((RUN/'device.json').read_text())
        if (device.get('status') != 'actual_driver_discovery_and_native_CudaUtils_compile_passed'
                or device.get('implementation_sha256') != refs['driver_preflight']['sha256']
                or device.get('slurm_job_id') != os.environ.get('SLURM_JOB_ID')
                or device.get('TRITON_LIBCUDA_PATH') != os.environ.get('TRITON_LIBCUDA_PATH')
                or device.get('cuInit_result') != 0
                or device.get('native_CudaUtils_compilation_passed') is not True):
            raise ValueError('Actual same-job native driver compilation gate required')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--phase', choices=['validate', 'train'], required=True)
    args = p.parse_args()
    plan = json.loads(checked({'path': args.plan, 'sha256': args.plan_sha256}).read_text())
    validate_retry(plan, args.phase)
    path = checked(plan['refs']['dispatcher'])
    spec = importlib.util.spec_from_file_location('frozen_pilot_dispatcher', path)
    dispatcher = importlib.util.module_from_spec(spec); spec.loader.exec_module(dispatcher)
    dispatcher.OUTPUT = RUN/'train'; dispatcher.RESOURCES = RUN
    native_command = dispatcher.command
    def retained_command(*args):
        argv = native_command(*args)
        return [argv[0], str(checked(plan['refs']['runtime_entrypoint'])),
                '--runtime-receipt', str(RUN/'autograd-runtime.json')] + argv[3:]
    dispatcher.command = retained_command
    dispatcher.main()


if __name__ == '__main__':
    main()

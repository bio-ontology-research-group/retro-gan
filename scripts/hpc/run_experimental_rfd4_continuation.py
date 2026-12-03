#!/usr/bin/env python3
"""Resume the successful bounded pilot's complete state to the frozen 200-update limit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

RUN = Path('outputs/experimental-rfd4-fragments-v1-train-continuation')
PACKED_RECOVERY_RUN = Path('outputs/experimental-rfd4-fragments-v1-train-continuation-packed-v4')
ADAPTER_SHA = '32dbc75089397f578dda6ac75caff1292fd59be07e059097d3532a8d0a756d48'
ENGINE_SHA = '218e8306136b25c08b85ff47d1b29ebf426fea6ead673919f4598d777505ae60'
PACKED_MODE = 'short_monitored_packed_resource_test'
PACKED_ATTEMPTS = [
    'experimental_fragments_v1:pristine_RFD4:Ec83_development:joint:17',
    'experimental_fragments_v1:pristine_RFD4:Ec83_development:joint:23',
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get('path'), str) or not isinstance(ref.get('sha256'), str):
        raise ValueError('Actual continuation evidence remains unresolved')
    p = Path(ref['path'])
    if p.is_symlink() or sha(p) != ref['sha256']:
        raise ValueError('Changed continuation evidence: ' + str(p))
    return p


def packed_attempts(plan):
    remaining = plan.get('remaining_attempt_ids', PACKED_ATTEMPTS)
    if (not isinstance(remaining, list) or not remaining
            or [attempt for attempt in PACKED_ATTEMPTS if attempt in remaining] != remaining):
        raise ValueError('Packed attempts must be an ordered subset of the original fixed draws')
    return remaining


def verify_prior_draws(plan, stopped):
    refs = plan['refs']
    remaining = packed_attempts(plan)
    for attempt in PACKED_ATTEMPTS:
        seed = attempt.rsplit(':', 1)[-1]
        evidence = stopped.get(f'pristine_seed{seed}', {})
        if attempt in remaining:
            no_simulation = (evidence.get('full_simulation_calls') == 0
                             or evidence.get('full_simulation_observed') is False)
            if (evidence.get('worker_started') is not False
                    and not (no_simulation and evidence.get('generated_structures') == 0)):
                raise ValueError('Packed recovery cannot repeat a sampled pristine draw')
            if evidence.get('attempt_receipt_sha256'):
                ref = refs[f'unfinished_pristine_{seed}_attempt']
                row = json.loads(checked(ref).read_text())
                if (ref['sha256'] != evidence['attempt_receipt_sha256']
                        or row.get('attempt_id') != attempt or row.get('valid') is not False
                        or row.get('structure_sha256')):
                    raise ValueError('Unfinished pristine attempt changed')
        else:
            ref = refs[f'retained_pristine_{seed}_attempt']
            row = json.loads(checked(ref).read_text())
            structure = checked(refs[f'retained_pristine_{seed}_structure'])
            if (evidence.get('valid') is not True or evidence.get('full_simulation_calls') != 1
                    or ref['sha256'] != evidence.get('attempt_receipt_sha256')
                    or row.get('attempt_id') != attempt or row.get('valid') is not True
                    or sha(structure) != row.get('structure_sha256')
                    or sha(structure) != evidence.get('structure_sha256')):
                raise ValueError('Retained pristine draw changed')


def validate(plan, *, packed=False):
    recovery = packed and plan.get('packed_recovery_of_job_id') is not None
    run = PACKED_RECOVERY_RUN if recovery else RUN
    if (plan.get('status') != 'parent_approved_experimental_fragment_training'
            or plan.get('study_id') != 'experimental_fragments_v1'
            or plan.get('gpu_continuation_authorized') is not True
            or plan.get('max_updates_this_run') != 200 or plan.get('learning_rate') != 1e-5
            or plan.get('implementation_sha256') != ADAPTER_SHA or plan.get('output') != str(run/'train')):
        raise ValueError('Only separately approved exact-state continuation to 200 is allowed')
    refs = plan['refs']
    for ref in refs.values(): checked(ref)
    if checked(refs['dispatcher']).resolve() != Path(__file__).resolve():
        raise ValueError('Continuation dispatcher identity differs')
    pilot = json.loads(checked(refs['pilot_training']).read_text())
    resume = json.loads(checked(refs['resume_receipt']).read_text())
    parent = json.loads(checked(refs['pilot_parent_review']).read_text())
    pilot_resume_ref = refs['pilot_resume_receipt'] if recovery else refs['resume_receipt']
    expected_update = 25
    if (pilot.get('status') != 'completed' or pilot.get('completed_updates') != 25
            or parent.get('status') != 'parent_verified_experimental_25_update_pilot'
            or parent.get('pilot_training_sha256') != refs['pilot_training']['sha256']
            or parent.get('resume_receipt_sha256') != pilot_resume_ref['sha256']):
        raise ValueError('Successful actual pilot and parent scientific review required')
    if packed:
        approval = json.loads(checked(refs['packed_parent_approval']).read_text())
        expected = {
                    'status': 'parent_approved_short_monitored_packed_resource_test',
                    'pilot_parent_review_sha256': refs['pilot_parent_review']['sha256'],
                    'resume_receipt_sha256': refs['resume_receipt']['sha256'],
                    'generation_activation_sha256': refs['generation_activation']['sha256'],
                    'attempt_ids': packed_attempts(plan),
        }
        if recovery:
            stopped = json.loads(checked(refs['prior_packed_result']).read_text())
            review = json.loads(checked(refs['parent_resume_review']).read_text())
            origin = plan['packed_recovery_of_job_id']
            expected_update = plan['resume_update']
            if (expected_update not in range(25, 200, 25)
                    or stopped.get('job_id') != origin
                    or stopped.get('checkpoint_update') != expected_update
                    or stopped.get('checkpoint_receipt_sha256') != refs['resume_receipt']['sha256']
                    or stopped.get('checkpoint_state_sha256') != resume['state_sha256']
                    or stopped.get('final_adapter_selected') is not False
                    or review.get('status') != 'parent_verified_exact_packed_resume'
                    or review.get('source_job_id') != origin or review.get('update') != expected_update
                    or review.get('resume_receipt_sha256') != refs['resume_receipt']['sha256']
                    or review.get('resume_state_sha256') != resume['state_sha256']
                    or review.get('final_selection_available') is not False):
                raise ValueError('Packed recovery requires a parent-reviewed latest checkpoint and preserved pristine evidence')
            verify_prior_draws(plan, stopped)
            expected.update(packed_recovery_of_job_id=origin, resume_update=expected_update,
                            prior_packed_result_sha256=refs['prior_packed_result']['sha256'],
                            parent_resume_review_sha256=refs['parent_resume_review']['sha256'])
        if (plan.get('resource_mode') != PACKED_MODE
                or parent.get('ORIX_continuation_utilization_passed') is not False
                or approval != expected):
            raise ValueError('Explicit packed resource test authorization required')
    elif plan.get('resource_mode') == PACKED_MODE or parent.get('ORIX_continuation_utilization_passed') is not True:
        raise ValueError('Standalone utilization approval required')
    if (resume.get('update') != expected_update or resume.get('resume_supported') is not True
            or resume.get('implementation_sha256') != ENGINE_SHA
            or resume.get('gpu_name') != plan.get('gpu_name')
            or resume.get('prepared_manifest_sha256') != plan.get('prepared_manifest_sha256')
            or resume.get('baseline_execution_sha256') != plan.get('baseline_execution_sha256')):
        raise ValueError('Current full-state receipt must bind the approved update and the same GPU/data/engine')
    state = checked(refs['resume_receipt']).parent/'state.pt'
    if sha(state) != resume['state_sha256']:
        raise ValueError('Current optimizer/RNG/sampler state changed')
    if refs['prepared_manifest']['sha256'] != plan['prepared_manifest_sha256'] or refs['baseline_execution']['sha256'] != plan['baseline_execution_sha256']:
        raise ValueError('Prepared/baseline bindings changed')
    return checked(refs['resume_receipt'])


def command(plan, plan_path, digest, resume):
    output = Path(plan.get('output', RUN/'train'))
    return [sys.executable, plan['refs']['runtime_entrypoint']['path'],
            '--runtime-receipt', str(output.parent/'autograd-runtime.json'), 'train',
            '--source', 'outputs/tools/rfd4-db115afc', '--bundle', 'checkpoints/joint-codesign/rfd4',
            '--prepared', str(Path(plan['refs']['prepared_manifest']['path']).parent),
            '--prepared-sha256', plan['prepared_manifest_sha256'],
            '--baseline-execution', plan['refs']['baseline_execution']['path'], '--output', str(output),
            '--parent-approval', str(plan_path), '--parent-approval-sha256', digest,
            '--lr', '1e-5', '--max-updates', '200', '--resume', str(resume), '--threads', '8']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True); p.add_argument('--plan-sha256', required=True)
    p.add_argument('--phase', choices=['validate','train'], required=True)
    args = p.parse_args()
    plan = json.loads(checked({'path':str(args.plan),'sha256':args.plan_sha256}).read_text())
    resume = validate(plan); argv = command(plan,args.plan,args.plan_sha256,resume)
    if args.phase == 'validate':
        print(json.dumps({'status':'continuation_evidence_verified','command':argv})); return
    import torch
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_properties(0).name != plan['gpu_name']:
        raise ValueError('Continuation requires identical pilot GPU model')
    if (RUN/'train').exists(): raise ValueError('Continuation output exists; no automatic restart')
    marker = RUN/'attempt.json'
    record = {'status':'started','slurm_job_id':os.environ.get('SLURM_JOB_ID'), 'command':argv,
              'plan_sha256':args.plan_sha256,'resumed_from_receipt_sha256':sha(resume)}
    with marker.open('x') as f: json.dump(record,f,indent=2)
    result = subprocess.run(argv)
    record.update(returncode=result.returncode,status='completed' if result.returncode == 0 else 'failed')
    marker.write_text(json.dumps(record,indent=2)+'\n'); raise SystemExit(result.returncode)


if __name__ == '__main__': main()

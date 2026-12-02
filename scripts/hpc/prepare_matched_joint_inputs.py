#!/usr/bin/env python3
"""CPU-only orchestration of reviewed input preparers; never sample a model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_receipt(task):
    """Reject wrong lengths, retained fixtures or visible sequence/coordinates."""
    prepared = Path(task['prepared'])
    receipt = Path(task['receipt'])
    x = json.loads(receipt.read_text())
    expected = {k: n for k, n in task['lengths'].items() if n}
    if x.get('status') != 'passed':
        raise ValueError('Native CPU gate did not pass')
    if task['model'] == 'rfd3na':
        if x.get('native_polymer_residues') != expected:
            raise ValueError('RFD3 input lengths differ')
        for field in ('fixed_sequence_atoms', 'fixed_coordinate_atoms', 'fixture_atoms_retained'):
            if x.get(field) != 0:
                raise ValueError('RFD3 visible condition or retained parser fixture')
        for chain in x['chain_conditioning_masks']:
            if chain['fixed_sequence_atoms'] != 0 or chain['fixed_coordinate_atoms'] != 0:
                raise ValueError('RFD3 chain is conditioned')
        manifest = json.loads((prepared / 'manifest.json').read_text())
        if x['prepared_manifest'] != manifest:
            raise ValueError('RFD3 manifest binding differs')
        for name, field in [('case.json', 'case_sha256'), ('input.json', 'input_sha256')]:
            if sha(prepared / name) != manifest[field]:
                raise ValueError('RFD3 prepared content changed')
        if json.loads((prepared / 'case.json').read_text())['expected_polymers'] != expected:
            raise ValueError('RFD3 case polymer counts differ')
    else:
        if x.get('expected_polymers') != expected or sha(prepared / 'input.cif') != x['input_sha256']:
            raise ValueError('RFD4 lengths or input binding differ')
        audits = x['invariance_audit']['encoder_invariance']
        if set(audits) != {'conditioning', 'sequence_representation', 'pair_representation'}:
            raise ValueError('RFD4 missing native encoder invariance')
        if any(not a['exactly_equal'] or a['max_absolute_difference'] != 0 for a in audits.values()):
            raise ValueError('RFD4 input leaks placeholder information')
        if x.get('full_noise_required_at_inference') is not True:
            raise ValueError('RFD4 full-noise contract absent')
    return {'receipt_sha256': sha(receipt), 'expected_polymers': expected, 'status': 'passed'}


def commands(task, runtime):
    lengths = task['lengths']
    if task['model'] == 'rfd4':
        return [[runtime['rfd4_python'], '-m', 'retro_gan.models.joint_benchmark_inputs',
                 '--source', 'outputs/tools/rfd4-db115afc', '--bundle', 'checkpoints/joint-codesign/rfd4',
                 '--fixtures', 'data/structure_reference/joint_parser_templates_v1',
                 '--protein-length', str(lengths['protein']), '--rna-length', str(lengths['rna']),
                 '--threads', '8', '--output', task['prepared']]]
    prefix = [runtime['rfd3na_python'], '-m', 'retro_gan.models.joint_diffusion']
    return [prefix + ['prepare', '--mode', task['mode'],
                     '--parser-template', 'configs/joint_codesign/upstream/AMP.pdb',
                     '--protein-length', str(lengths['protein']), '--rna-length', str(lengths['rna']),
                     '--output', task['prepared']],
            prefix + ['preflight', '--prepared', task['prepared'],
                      '--source', 'outputs/tools/foundry-1acc43ad',
                      '--checkpoint', 'checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt',
                      '--checkpoint-receipt', 'checkpoints/joint-codesign/rfd3na/manifest.json',
                      '--output', str(Path(task['receipt']).parent)]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--case-index', type=int, choices=range(8), required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only input preparation requires hidden GPUs')
    for name, digest in plan['pinned_files'].items():
        if sha(name) != digest:
            raise ValueError('Pinned source/input changed: ' + name)
    output = Path(plan['output'])
    output.mkdir(parents=True, exist_ok=True)
    logdir = output / ('case-' + str(a.case_index))
    logdir.mkdir(exist_ok=False)
    for task in plan['tasks']:
        if task['owner_case_index'] != a.case_index:
            continue
        report = {'task': task, 'plan_sha256': sha(a.plan), 'sampling_executed': False,
                  'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'status': 'started'}
        report_path = logdir / (task['id'] + '.json')
        report_path.write_text(json.dumps(report, indent=2) + '\n')
        start = time.monotonic()
        try:
            if task['reuse']:
                for name, digest in task['reuse_hashes'].items():
                    if sha(name) != digest:
                        raise ValueError('Reused CPU preparation changed: ' + name)
            else:
                report['commands'] = commands(task, plan['runtime'])
                with (logdir / (task['id'] + '.log')).open('x') as log:
                    for command in report['commands']:
                        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
            report['verification'] = validate_receipt(task)
            report['status'] = 'passed'
        except Exception as exc:
            report.update(status='failed', error=repr(exc))
            raise
        finally:
            report['elapsed_seconds'] = time.monotonic() - start
            report_path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()

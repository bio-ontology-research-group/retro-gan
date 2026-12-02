#!/usr/bin/env python3
"""Run the remaining frozen native RF3 controls without retrying or selecting cases."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time

import run_rf3_evaluator as helper

HELPER_SHA = 'cec52ac476e7b08fd4338cc8c087bce33602a526090432cc362c141b2d96ed54'
SETTINGS_SHA = '90d7d007ea22f30113774029e47639ed943ea2bc7aa8ff06592beab4fca6e32a'
CASE_IDS = ('Ec83_development', 'Eco1_Ec86', 'Eco2_Ec67', 'Eco7_Ec78',
            'Eco8', 'ATPase_associated_IA', 'Kva2_IX')
REUSE_HASHES = {
    'prepared.json': '503c82a1baaecaf7492132d2f5fc7220c1d7b2fe2b3f4034ff37eb0ed3822364',
    'execution.json': 'ace910bb3704241339b912a5fef97ffc75b1a928ac5dab4c3376ffe28b0fdb4b',
    'assessment.json': '9c25ea810b8a78355f30916aff47378d701752d542534d2ec78b5b8fe6a67c94',
}


def load(path):
    return json.loads(Path(path).read_text())


def verify_reused(directory):
    """Reuse the exact completed GPU result, never a new draw or CPU alternative."""
    directory = Path(directory)
    for name, digest in REUSE_HASHES.items():
        if helper.sha(directory / name) != digest:
            raise ValueError('Completed Ec83 receipt changed: ' + name)
    execution = load(directory / 'execution.json')
    if execution['status'] != 'completed':
        raise ValueError('Reused prediction was not completed')
    if helper.sha(directory / 'input.json') != load(directory / 'prepared.json')['native_input_sha256']:
        raise ValueError('Reused native input changed')
    for name, digest in execution['artifact_hashes'].items():
        if helper.sha(directory / name) != digest:
            raise ValueError('Reused prediction artifact changed: ' + name)
    return dict(REUSE_HASHES)


def make_plan(args):
    helper_path = Path(helper.__file__).resolve()
    if helper.sha(helper_path) != HELPER_SHA or helper.sha(args.settings) != SETTINGS_SHA:
        raise ValueError('Fixed evaluator or settings changed')
    if helper.sha(args.panel) != helper.NATIVE_PANEL_SHA:
        raise ValueError('Frozen experimental panel changed')
    panel = load(args.panel)
    if tuple(row['case_id'] for row in panel['cases']) != CASE_IDS:
        raise ValueError('Expected all seven ordered frozen cases')
    cases = []
    for row in panel['cases']:
        name = row['case_id']
        input_path = args.panel.parent / name / 'native_binary.yaml'
        observed = args.panel.parent / name / 'observed_target_atoms.jsonl'
        binding = helper.observed_reference_binding(args.panel, name, input_path, observed)
        lengths = {c['canonical_chain']: len(c['deposited_sequence']) for c in row['chains']}
        cases.append({'case_id': name, 'reference_binding': binding,
                      'protein_residues': lengths['A'], 'rna_residues': lengths['B'],
                      'input': str(input_path), 'observed_atoms': str(observed),
                      'reused': name == CASE_IDS[0]})
    return {'status': 'fixed_native_controls_no_outcome_selection',
            'planned_case_count': 7, 'new_prediction_count': 6,
            'development_count': 1, 'structural_transfer_group_count': 6,
            'panel': str(args.panel), 'panel_sha256': helper.sha(args.panel),
            'helper_sha256': HELPER_SHA, 'orchestrator_sha256': helper.sha(__file__),
            'settings': str(args.settings), 'settings_sha256': SETTINGS_SHA,
            'source': str(args.source), 'bundle': str(args.bundle),
            'reused_directory': str(args.reuse), 'reused_receipts': verify_reused(args.reuse),
            'cases': cases,
            'failure_policy': 'one attempt per phase; retain every case; no replacements or retries',
            'interpretation': panel['protocol']}


def command(plan, row, output, phase):
    cmd = [sys.executable, str(Path(helper.__file__).resolve()), '--phase', phase,
           '--source', plan['source'], '--bundle', plan['bundle'],
           '--settings', plan['settings'], '--input', row['input'],
           '--name', row['case_id'], '--output', str(output)]
    if phase == 'assess':
        cmd += ['--native-panel', plan['panel'], '--native-case', row['case_id'],
                '--reference-observed-atoms', row['observed_atoms']]
    return cmd


def attempt(root, plan, row, phase):
    """A durable start marker prevents repeating even an interrupted subprocess."""
    name = row['case_id']
    receipt = root / 'attempts' / f'{name}.{phase}.json'
    receipt.parent.mkdir(exist_ok=True)
    report = {'case_id': name, 'phase': phase, 'status': 'running',
              'plan_sha256': helper.sha(root / 'plan.json'),
              'command': command(plan, row, root / 'cases' / name, phase)}
    # Exclusive creation refuses repeats after success, failure, or scheduler interruption.
    with receipt.open('x') as stream:
        json.dump(report, stream)
    start = time.monotonic()
    try:
        with (root / 'attempts' / f'{name}.{phase}.log').open('x') as log:
            result = subprocess.run(report['command'], stdout=log, stderr=subprocess.STDOUT,
                                    check=False)
        report.update(returncode=result.returncode,
                      status='completed' if result.returncode == 0 else 'failed')
    except Exception as exc:
        report.update(status='failed', error=repr(exc))
    finally:
        report['elapsed_seconds'] = time.monotonic() - start
        helper.write(receipt, report)
    return report['status'] == 'completed'


def status_row(root, plan, row):
    """Missing, interrupted and failed attempts remain in the seven-case denominator."""
    result = dict(row)
    if row['reused']:
        directory = Path(plan['reused_directory'])
        result.update(status='assessed', reused=True)
    else:
        directory = root / 'cases' / row['case_id']
        result['status'] = 'not_started'
        result['attempts'] = {}
        for phase in ('prepare', 'predict', 'assess'):
            path = root / 'attempts' / f"{row['case_id']}.{phase}.json"
            if not path.exists():
                break
            report = load(path)
            if report['plan_sha256'] != helper.sha(root / 'plan.json'):
                raise ValueError('Attempt belongs to a different plan')
            result['attempts'][phase] = {'status': report['status'], 'sha256': helper.sha(path)}
            if report['status'] != 'completed':
                result['status'] = phase + '_' + ('incomplete' if report['status'] == 'running' else report['status'])
                if report['status'] == 'running':
                    result['unfinished_marker_interpretation'] = 'Durable start without completion; may be interrupted or terminated. No scheduler liveness claim.'
                break
            result['status'] = {'prepare': 'prepared', 'predict': 'predicted', 'assess': 'assessed'}[phase]
    result['output_directory'] = str(directory)
    for name in ('prepared.json', 'execution.json', 'assessment.json'):
        if (directory / name).is_file():
            result[name + '_sha256'] = helper.sha(directory / name)
    if result['status'] == 'assessed':
        assessment = load(directory / 'assessment.json')
        execution = load(directory / 'execution.json')
        if (assessment['native_reference_binding'] != row['reference_binding']
                or assessment['execution_sha256'] != helper.sha(directory / 'execution.json')
                or execution['status'] != 'completed'
                or execution['identity']['settings_sha256'] != SETTINGS_SHA):
            raise ValueError('Assessment does not bind the planned native case')
        for relative, digest in execution['artifact_hashes'].items():
            if helper.sha(directory / relative) != digest:
                raise ValueError('Assessed prediction artifact changed')
        result['assessment'] = assessment
    return result


def summarize(root, plan):
    rows = [status_row(root, plan, row) for row in plan['cases']]
    return {'plan_sha256': helper.sha(root / 'plan.json'), 'planned_case_count': 7,
            'assessed_count': sum(row['status'] == 'assessed' for row in rows),
            'status_counts': dict(Counter(row['status'] for row in rows)),
            'cases': rows, 'interpretation': plan['interpretation'],
            'pooling': 'Retain development versus structural-transfer labels; no success-only denominator.'}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'predict', 'assess'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-index', type=int, choices=range(6))
    parser.add_argument('--source', type=Path, default=Path('outputs/tools/foundry-1acc43ad'))
    parser.add_argument('--bundle', type=Path, default=Path('checkpoints/joint-codesign/rf3'))
    parser.add_argument('--panel', type=Path, default=Path('data/structure_reference/transfer_panel_v1/manifest.json'))
    parser.add_argument('--settings', type=Path, default=Path('configs/joint_codesign/rf3_evaluation_v1.json'))
    parser.add_argument('--reuse', type=Path, default=Path('outputs/joint-rf3-input-ibex-cached-v1'))
    args = parser.parse_args(argv)
    if (args.phase == 'predict') != (args.case_index is not None):
        parser.error('--case-index is required only for predict')
    plan = make_plan(args)
    if args.phase == 'prepare':
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / 'cases').mkdir()
        helper.write(args.output / 'plan.json', plan)
        for row in plan['cases'][1:]:
            attempt(args.output, plan, row, 'prepare')
        helper.write(args.output / 'preparation_summary.json', summarize(args.output, plan))
        return
    if load(args.output / 'plan.json') != plan:
        raise ValueError('Frozen plan/source/input identity changed')
    if args.phase == 'predict':
        row = plan['cases'][args.case_index + 1]
        if status_row(args.output, plan, row)['status'] != 'prepared':
            raise ValueError('Case not prepared or prediction already attempted; no retry')
        if not attempt(args.output, plan, row, 'predict'):
            raise SystemExit(1)
        return
    if (args.output / 'summary.json').exists():
        raise ValueError('Final summary already exists')
    for row in plan['cases'][1:]:
        if status_row(args.output, plan, row)['status'] == 'predicted':
            attempt(args.output, plan, row, 'assess')
    helper.write(args.output / 'summary.json', summarize(args.output, plan))


if __name__ == '__main__':
    main()

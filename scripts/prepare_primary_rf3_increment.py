#!/usr/bin/env python3
"""Reconcile verified primary draws and prepare only unregistered fixed RF3 inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import prepare_joint_rf3_panel as shared
from retro_gan.evaluation import joint_structure
from retro_gan.models import joint_benchmark

PLAN = Path('outputs/matched-joint-final-plan-v1/planned_attempts.json')
PROFILE_INPUT = Path('work/ibex-rfd3-completed-20261203/combined_profile_inputs.interim-v2.json')
FINAL_RFD4 = Path('reports/joint-codesign/rfd4-final-chunk11-56959706-review.json')
CASCADE = Path('reports/joint-codesign/ligandmpnn-primary-available-result-436254.json')
REGISTRY = Path('configs/joint_codesign/rf3_existing_predictions_v3.json')
EXPANDED = Path('configs/hpc/rf3_expanded20_array_v1.json')
EXPANDED_LAUNCH = Path('reports/joint-codesign/rf3-expanded20-launch-56983966.json')
WORKER = Path('outputs/source-audit/rf3-transfer-controls-54e03bfd/scripts/run_rf3_evaluator.py')
SETTINGS = Path('configs/joint_codesign/rf3_evaluation_v1.json')
SOURCE = Path('outputs/tools/foundry-1acc43ad')
BUNDLE = Path('checkpoints/joint-codesign/rf3')


def checked(entry):
    path = Path(entry['path'])
    if shared.sha(path) != entry['sha256']:
        raise ValueError(f'Changed reviewed input: {path}')
    return path


def actual_sequence(row):
    atoms, _ = joint_structure.read_atoms(row['structure_path'])
    polymers = {'protein': ('A', 'rt'), 'rna': ('B', 'rna')}
    expected_chains = set()
    for polymer, (canonical, prefix) in polymers.items():
        if row.get(prefix + '_sequence') is None:
            continue
        chain = row[polymer + '_chain']
        offset = row[polymer + '_residue_offset']
        expected_chains.add(chain)
        residues = joint_structure.chain_residues(atoms, chain)
        sequence = joint_structure.sequence_from_residues(residues, canonical)
        if (sequence != row[prefix + '_sequence'] or joint_benchmark.digest(sequence) != row[prefix + '_sha256']
                or sorted(residues) != list(range(1 + offset, len(sequence) + 1 + offset))):
            raise ValueError(f'Structure-derived sequence or position mismatch: {row["design_id"]}')
    if expected_chains != {key[0] for key in atoms}:
        raise ValueError(f'Unexpected generated polymer chains: {row["design_id"]}')


def generation_sources():
    sources = [checked(entry) for entry in shared.load(PROFILE_INPUT)['records']]
    last_rfd4 = shared.load(FINAL_RFD4)
    staged = checked({'path': last_rfd4['retrieval_manifest'], 'sha256': last_rfd4['retrieval_manifest_sha256']})
    for row in last_rfd4['rows']:
        path = Path(row['output_root']) / 'output_records.jsonl'
        raw = json.loads(path.read_text())
        if any(raw[k] != row[v] for k, v in [('design_id', 'attempt_id'), ('structure_sha256', 'structure_sha256'),
                                             ('execution_receipt_sha256', 'execution_sha256')]):
            raise ValueError('Completed RFD4 monomer differs from reviewed retrieval')
        sources.append(path)
    cascade = {row['attempt_id']: row for row in shared.load(CASCADE)['draws']}
    for path in sorted(Path('outputs/matched-joint-rfd3-ligandmpnn-available-v1').glob('*/output_records.jsonl')):
        raw = json.loads(path.read_text())
        evidence = cascade.pop(raw['design_id'])
        checked({'path': str(path.with_name('attempt.json')), 'sha256': evidence['attempt_receipt_sha256']})
        if raw['structure_sha256'] != evidence['output_structure_sha256'] or raw['rt_sha256'] != evidence['rt_sequence_sha256']:
            raise ValueError('Verified cascade output identity differs')
        sources.append(path)
    if cascade:
        raise ValueError('A verified cascade record is missing')
    return sources, staged


def prior_predictions():
    reuse = {row['design_id']: row for row in shared.load(REGISTRY)['attempts']}
    expanded = shared.load(EXPANDED)
    launch = shared.load(EXPANDED_LAUNCH)
    if (expanded['source_plan_sha256'] != shared.PLAN_SHA or expanded['fixed_subset_count'] != 104
            or launch['GPU_array_job_id'] != '56983966' or not launch['verified_whole_array_afterany']
            or launch['submissions'][0]['returncode'] != 0
            or launch['submissions'][0]['stdout'].strip() != str(launch['GPU_array_job_id'])
            or shared.sha(EXPANDED) not in launch['submissions'][0]['command']):
        raise ValueError('Expanded registered prediction evidence changed')
    cases = {row['design_id']: row for row in expanded['cases']}
    if len(reuse) != 13 or len(cases) != 20 or set(reuse) & set(cases):
        raise ValueError('Expected 33 unique previously registered predictions')
    return reuse, cases


def build(out):
    if shared.sha(PLAN) != shared.PLAN_SHA or shared.sha(WORKER) != shared.WORKER_SHA or shared.sha(SETTINGS) != shared.SETTINGS_SHA:
        raise ValueError('Frozen source/evaluation plan changed')
    reuse, expanded = prior_predictions()
    plan = shared.load(PLAN)
    sources, rfd4_retrieval = generation_sources()
    out.mkdir(parents=True)
    (out / 'inputs').mkdir()
    records = []
    for path in sources:
        for line in path.read_text().splitlines():
            row = shared.portable_record(json.loads(line))[0]
            if row['valid']:
                checked({'path': row['structure_path'], 'sha256': row['structure_sha256']})
                actual_sequence(row)
            records.append(row)
    counts = Counter(row['generator'] for row in records if row['valid'])
    if counts != {'rfd4_unchanged': 48, 'rfd3na_unchanged': 18, 'rfd3na_ligandmpnn': 17}:
        raise ValueError(f'Available draw inventory differs: {counts}')
    normalized = out / 'verified_records.jsonl'
    normalized.write_text(''.join(json.dumps(r, sort_keys=True) + '\n' for r in records))
    pairs = checked(shared.load(PROFILE_INPUT)['refs']['pairs'])
    joint_benchmark.index(SimpleNamespace(planned=PLAN, pairs=pairs, records=[normalized], output=out / 'index'))
    rows = [json.loads(x) for x in (out / 'index/design_index.jsonl').read_text().splitlines()]
    cases = []
    for row in shared.selected_rows(plan, rows):
        identifier = row['design_id']
        name = 'refold_' + joint_benchmark.digest(identifier)[:20]
        payload, missing = shared.sequence_payload(row)
        case = {'design_id': identifier, 'case_id': row['case_id'], 'evaluation_group': row['evaluation_group'],
                'condition': row['condition'], 'mode': row['mode'], 'source_valid': row['valid'],
                'source_failure_reasons': row['failure_reasons'], 'unavailable_reasons': missing,
                'sequence_hashes': {k: row[k + '_sha256'] for k in ('rt', 'rna')},
                'input': None, 'commands': None, 'reference': None, 'reused_prediction': None}
        if identifier in reuse:
            case.update(status='existing_prediction_registered_no_new_attempt',
                        reused_prediction=shared.verify_reuse(reuse[identifier], row, payload))
        elif identifier in expanded:
            existing = expanded[identifier]
            checked(existing['native_gate']['prepared'])
            checked(existing['native_gate']['native_input'])
            old = existing['ledger_row']
            if shared.load(checked(old['input'])) != payload or old['sequence_hashes'] != case['sequence_hashes']:
                raise ValueError('Registered expanded prediction no longer matches source sequences')
            case.update(status='existing_prediction_registered_no_new_attempt',
                        reused_prediction={'GPU_job_id': 56983966, 'array_plan': shared.ref(EXPANDED),
                                           'launch_receipt': shared.ref(EXPANDED_LAUNCH), 'design_id': identifier})
        elif row['condition'].startswith('rfd4_retron_validation_selected'):
            case.update(status='primary_adaptation_unavailable')
        elif not row['valid'] or payload is None:
            case.update(status='unavailable_sequences')
        else:
            inp = out / 'inputs' / f'{name}.json'
            shared.write(inp, payload)
            reference = shared.reference_for(row)
            if row['mode'] == 'joint_redesign':
                reference['scope'] = 'generated_backbone_only_protein_and_unchanged_RNA_scaffold_assessment'
            case.update(status='ready_for_native_CPU_preparation', input=shared.ref(inp), reference=reference,
                        commands=shared.commands(WORKER, SETTINGS, SOURCE, BUNDLE, inp,
                                                shared.PREDICTION_ROOT / name, name, reference))
            shared.require_existing_registration(identifier, payload, {}, shared.PREDICTION_ROOT / name)
        cases.append(case)
    states = Counter(c['status'] for c in cases)
    if states['existing_prediction_registered_no_new_attempt'] != 33 or states['primary_adaptation_unavailable'] != 24:
        raise ValueError('Frozen registered/unavailable denominator changed')
    ledger = out / 'refold_ledger.json'
    shared.write(ledger, {'planned_attempts': shared.ref(PLAN), 'fixed_subset_count': 104, 'worker': shared.ref(WORKER),
                          'settings': shared.ref(SETTINGS), 'cases': cases, 'quality_selection': False})
    manifest = out / 'manifest.json'
    shared.write(manifest, {'status': 'primary_fixed104_increment_prepared_no_native_CPU_submission',
                            'implementation': shared.ref(Path(shared.__file__)), 'builder': shared.ref(Path(__file__)),
                            'ledger': shared.ref(ledger), 'counts': dict(states), 'verified_draw_counts': dict(counts),
                            'paired_index': shared.ref(out / 'index/design_index_manifest.json'),
                            'source_artifacts': [shared.ref(p) for p in
                                [PROFILE_INPUT, FINAL_RFD4, rfd4_retrieval, CASCADE, REGISTRY, EXPANDED, EXPANDED_LAUNCH, *sources]]})
    print(json.dumps({'manifest': shared.ref(manifest), 'counts': states,
                      'new_case_ids': [r['design_id'] for r in cases if r['commands']]}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    build(p.parse_args().output)

#!/usr/bin/env python3
"""Final supplementary validation selection; catalog qualification is never asserted."""
import argparse
import json
import math
import hashlib
import re
from pathlib import Path

from retro_gan.models.experimental_rfd4_training import validate_prepared, ENGINE_SHA
from retro_gan.models.joint_rfd4_training import PROTOCOL
from retro_gan.models.joint_diffusion import file_sha, write_json

ADAPTER_IMPLEMENTATION_SHA = '32dbc75089397f578dda6ac75caff1292fd59be07e059097d3532a8d0a756d48'
PREPARED_SHA = '6aaa6145d515b11327e42d0e0b2d567b30e49f0a02ac45029359f392529ac7f1'


def read(path): return json.loads(Path(path).read_text())


def checked(ref):
    path = Path(ref['path'])
    if path.is_symlink() or not path.is_file() or file_sha(path) != ref['sha256']:
        raise ValueError('Supplementary selection artifact changed: ' + str(path))
    return path


def ref(path): return {'path': str(path), 'sha256': file_sha(path)}


def validate_final_history(report, history, prepared):
    """No outcome tuning: use the existing strict-improvement/patience rule exactly."""
    if (report.get('status') != 'completed' or report.get('capped_resource_pilot') is not False
            or report.get('max_updates_this_run') != 200 or report.get('learning_rate') != 1e-5
            or report.get('protocol') != PROTOCOL or report.get('implementation_sha256') != ENGINE_SHA):
        raise ValueError('Only a final200-budget native trial, never interim25, is selectable')
    completed = report.get('completed_updates')
    if type(completed) is not int or completed not in range(25, 201, 25):
        raise ValueError('Completed native update count changed')
    if [r.get('update') for r in history] != list(range(0, completed + 1, 25)):
        raise ValueError('Complete fixed validation history required')
    val = {r['case_id'] for r in prepared['cases'] if r['split'] == 'validation'}
    train = {r['case_id'] for r in prepared['cases'] if r['split'] == 'train'}
    if val != {'Kva2_IX'} or train != {'Ec83_development', 'Eco7_Ec78', 'ATPase_associated_IA'}:
        raise ValueError('Supplementary validation/training groups changed')
    best = math.inf; best_update = None; bad = 0
    for entry in history:
        loss = entry.get('selection_loss')
        if not isinstance(loss, (float, int)) or not math.isfinite(loss):
            raise ValueError('Nonfinite validation loss')
        if len(entry['cases']) != 1 or {r['case_id'] for r in entry['cases']} != val:
            raise ValueError('Selection includes wrong or duplicated validation group')
        case = entry['cases'][0]
        expected_case = next(r for r in prepared['cases'] if r['case_id'] == case['case_id'])
        if case.get('evaluation_group') != expected_case['evaluation_group']:
            raise ValueError('Validation evaluation group changed')
        if [r['noise_time'] for r in case['noise_grid_results']] != PROTOCOL['validation_time_grid']:
            raise ValueError('Nine fixed validation noise levels required')
        seed = int(hashlib.sha256(case['case_id'].encode()).hexdigest()[:8], 16)
        levels = case['noise_grid_results']
        for j, row in enumerate(levels):
            value = row.get('native_optimized_loss')
            if row.get('noise_seed') != (seed+j) % 2**32 or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Validation noise seed or finite native loss changed')
        if not math.isclose(case['native_optimized_loss'], sum(r['native_optimized_loss'] for r in levels)/len(levels), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError('Validation mean differs from the nine native losses')
        if loss != case['native_optimized_loss']:
            raise ValueError('Selection differs from the sole validation group loss')
        if loss < best: best, best_update, bad = loss, entry['update'], 0
        elif entry['update'] > 0: bad += 1
        if bad >= PROTOCOL['patience_checks'] and entry['update'] != completed:
            raise ValueError('Training continued after native early stopping')
    if completed < 200 and bad < PROTOCOL['patience_checks']:
        raise ValueError('Early final result lacks the fixed patience stopping condition')
    if report.get('selected_update') != best_update or report.get('selected_validation_loss') != best:
        raise ValueError('Selected update is not the earliest strict validation minimum')
    draws = report.get('training_case_draws', [])
    if len(draws) != completed * PROTOCOL['effective_batch'] or set(draws) != train:
        raise ValueError('Training draw coverage/budget differs from the three TRAIN groups')
    gradient = report.get('both_polymer_gradient_audit', {})
    if set(gradient) != {'protein', 'rna'} or any(not math.isfinite(r.get('gradient_l2', math.nan)) or r['gradient_l2'] <= 0 for r in gradient.values()):
        raise ValueError('Both polymers must contribute actual finite positive gradients')
    if any(row.get('case_id') not in train for row in gradient.values()):
        raise ValueError('Gradient evidence must come from TRAIN')
    for field in ['final_adapter_sha256', 'initial_adapter_sha256', 'selected_adapter_state_sha256']:
        if not isinstance(report.get(field), str) or not re.fullmatch('[0-9a-f]{64}', report[field]):
            raise ValueError('Explicit native adapter state SHA256 required: '+field)
    if report.get('final_adapter_sha256') == report.get('initial_adapter_sha256'):
        raise ValueError('No optimizer-induced adapter change')
    unchanged = report.get('selected_adapter_state_sha256') == report.get('initial_adapter_sha256')
    if report.get('selected_adapter_is_unchanged_baseline') is not unchanged:
        raise ValueError('Stepzero/baseline selection status is inconsistent')
    error = report.get('reload_validation_max_loss_difference', math.inf)
    if not math.isfinite(error) or error > 1e-5:
        raise ValueError('Official strict adapter reload proof is missing')


def verify_training_report(path, prepared, release, *, adapter=None):
    path, prepared = Path(path), Path(prepared)
    if file_sha(prepared/'manifest.json') != PREPARED_SHA:
        raise ValueError('Original supplementary CPU preparation required')
    manifest = read(prepared/'manifest.json')
    inventory = read(checked(manifest['evidence_manifest'])); protocol = read(checked(manifest['study_protocol']))
    validate_prepared(manifest, inventory, protocol)
    if manifest['implementation_sha256'] != ADAPTER_IMPLEMENTATION_SHA:
        raise ValueError('Supplementary evidence adapter changed')
    report = read(path)
    if (report.get('prepared_manifest_sha256') != PREPARED_SHA or report.get('release') != release
            or manifest.get('release') != release):
        raise ValueError('Training data or released checkpoint identity differs')
    supplemental = read(path.parent/'experimental_training.json')
    if (supplemental.get('status') != 'completed' or supplemental.get('study_id') != 'experimental_fragments_v1'
            or checked(supplemental['shared_training_receipt']).resolve() != path.resolve()
            or supplemental['prepared_manifest']['sha256'] != PREPARED_SHA
            or supplemental.get('completed_updates') != report.get('completed_updates')
            or supplemental.get('selected_update') != report.get('selected_update')):
        raise ValueError('Final supplementary wrapper completion evidence required')
    training_approval = read(checked(supplemental['parent_approval']))
    if (training_approval.get('status') != 'parent_approved_experimental_fragment_training'
            or training_approval.get('max_updates_this_run') != 200
            or training_approval.get('prepared_manifest_sha256') != PREPARED_SHA
            or training_approval.get('implementation_sha256') != ADAPTER_IMPLEMENTATION_SHA):
        raise ValueError('Final continuation must have its own prior parent approval')
    history_path = path.parent/'validation_history.json'
    if file_sha(history_path) != report.get('validation_history_sha256'):
        raise ValueError('Validation history changed')
    validate_final_history(report, read(history_path), manifest)
    adapter = Path(adapter or path.parent/'selected_adapter')
    for filename, field in [('adapter_model.safetensors', 'selected_adapter_file_sha256'),
                            ('adapter_config.json', 'selected_adapter_config_sha256')]:
        if file_sha(adapter/filename) != report.get(field):
            raise ValueError('Selected adapter bytes changed')
    return report


def verify_selected_adapter(selection_path, training_prepared, release, *, training_receipt=None, adapter=None):
    selection = read(selection_path)
    if (selection.get('status') != 'supplementary_validation_only_selection'
            or selection.get('study_id') != 'experimental_fragments_v1'
            or selection.get('test_or_evaluation_metrics_used') is not False
            or selection.get('prepared_manifest_sha256') != PREPARED_SHA or selection.get('release') != release):
        raise ValueError('Separate supplementary final validation selection required')
    path = Path(training_receipt) if training_receipt else Path(selection['selected_training_receipt'])
    if file_sha(path) != selection['selected_training_receipt_sha256']:
        raise ValueError('Selected final training report changed')
    adapter = Path(adapter or selection['selected_adapter']).resolve()
    report = verify_training_report(path, Path(training_prepared), release, adapter=adapter)
    approval = read(checked(selection['parent_final_approval']))
    expected = {'status': 'parent_approved_supplementary_final_adapter', 'study_id': 'experimental_fragments_v1',
                'prepared_manifest_sha256': PREPARED_SHA, 'training_receipt_sha256': file_sha(path),
                'selected_adapter_file_sha256': report['selected_adapter_file_sha256'],
                'selected_adapter_state_sha256': report['selected_adapter_state_sha256'],
                'test_or_evaluation_metrics_used': False}
    if any(approval.get(k) != v for k, v in expected.items()):
        raise ValueError('Parent final adapter activation is missing or bound to different evidence')
    for field in ['selected_adapter_file_sha256', 'selected_adapter_config_sha256', 'selected_adapter_state_sha256',
                  'selected_update', 'selected_validation_loss', 'selected_adapter_is_unchanged_baseline']:
        if selection.get(field) != report.get(field):
            raise ValueError('Selection differs from final validation report: ' + field)
    return {'adapter_path': str(adapter), 'selection_sha256': file_sha(selection_path),
            'training_receipt_sha256': file_sha(path), 'training_prepared_manifest_sha256': PREPARED_SHA,
            'adapter_file_sha256': report['selected_adapter_file_sha256'],
            'adapter_config_sha256': report['selected_adapter_config_sha256'],
            'adapter_state_sha256': report['selected_adapter_state_sha256'],
            'selected_update': report['selected_update'], 'selected_learning_rate': report['learning_rate'],
            'selected_adapter_is_unchanged_baseline': report['selected_adapter_is_unchanged_baseline'],
            'release': release, 'software': report['software'],
            'training_gpu_name': report['gpu_name'], 'training_precision': report['precision'],
            'training_receipt': str(path.resolve()),
            'scope': 'Exposed experimental-fragment study; no catalog qualification or unseen-generalization claim'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['training-receipt', 'prepared', 'parent-approval', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists(): raise ValueError('Fresh selection output required')
    release = read(args.prepared/'manifest.json')['release']
    report = verify_training_report(args.training_receipt, args.prepared, release)
    selection = {'status': 'supplementary_validation_only_selection', 'study_id': 'experimental_fragments_v1',
                 'test_or_evaluation_metrics_used': False, 'prepared_manifest_sha256': PREPARED_SHA,
                 'release': release, 'parent_final_approval': ref(args.parent_approval),
                 'selected_training_receipt': str(args.training_receipt.resolve()),
                 'selected_training_receipt_sha256': file_sha(args.training_receipt),
                 'selected_adapter': str((args.training_receipt.parent/'selected_adapter').resolve()),
                 **{k: report[k] for k in ['selected_adapter_file_sha256', 'selected_adapter_config_sha256',
                    'selected_adapter_state_sha256', 'selected_update', 'selected_validation_loss', 'selected_adapter_is_unchanged_baseline']}}
    # Validate approval before publishing a final selection receipt.
    approval = read(args.parent_approval)
    if (approval.get('status') != 'parent_approved_supplementary_final_adapter'
            or approval.get('training_receipt_sha256') != file_sha(args.training_receipt)
            or approval.get('prepared_manifest_sha256') != PREPARED_SHA
            or approval.get('selected_adapter_state_sha256') != report['selected_adapter_state_sha256']
            or approval.get('selected_adapter_file_sha256') != report['selected_adapter_file_sha256']
            or approval.get('study_id') != 'experimental_fragments_v1'
            or approval.get('test_or_evaluation_metrics_used') is not False):
        raise ValueError('Final parent selection activation does not bind this trial')
    args.output.parent.mkdir(parents=True, exist_ok=True); write_json(args.output, selection)


if __name__ == '__main__': main()

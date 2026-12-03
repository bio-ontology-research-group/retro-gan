import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def packed(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / 'scripts/hpc'))
    return importlib.import_module('run_experimental_rfd4_packed')


def test_packed_and_standalone_approvals_are_separate(packed, tmp_path):
    trainer = importlib.import_module('run_experimental_rfd4_continuation')

    def reference(name, value):
        p = tmp_path / name
        p.write_text(json.dumps(value))
        return {'path': str(p), 'sha256': trainer.sha(p)}

    state = reference('state.pt', 'current optimizer and RNG')
    resume = reference('receipt.json', {
        'update': 25, 'resume_supported': True, 'implementation_sha256': trainer.ENGINE_SHA,
        'gpu_name': 'NVIDIA H200', 'prepared_manifest_sha256': 'p', 'baseline_execution_sha256': 'b',
        'state_sha256': state['sha256'],
    })
    pilot = reference('pilot.json', {'status': 'completed', 'completed_updates': 25})
    parent = reference('parent.json', {
        'status': 'parent_verified_experimental_25_update_pilot',
        'pilot_training_sha256': pilot['sha256'], 'resume_receipt_sha256': resume['sha256'],
        'ORIX_continuation_utilization_passed': False,
    })
    activation = reference('activation.json', {'ids': packed.packed_attempts({})})
    approval = {
        'status': 'parent_approved_short_monitored_packed_resource_test',
        'pilot_parent_review_sha256': parent['sha256'], 'resume_receipt_sha256': resume['sha256'],
        'generation_activation_sha256': activation['sha256'], 'attempt_ids': packed.packed_attempts({}),
    }
    prepared = reference('prepared.json', {})
    baseline = reference('baseline.json', {})
    receipt = json.loads(Path(resume['path']).read_text())
    receipt.update(prepared_manifest_sha256=prepared['sha256'], baseline_execution_sha256=baseline['sha256'])
    resume = reference('receipt.json', receipt)
    parent_value = json.loads(Path(parent['path']).read_text())
    parent = reference('parent.json', dict(parent_value, resume_receipt_sha256=resume['sha256']))
    approval.update(pilot_parent_review_sha256=parent['sha256'], resume_receipt_sha256=resume['sha256'])
    refs = {'dispatcher': {'path': trainer.__file__, 'sha256': trainer.sha(trainer.__file__)},
            'pilot_training': pilot, 'resume_receipt': resume, 'pilot_parent_review': parent,
            'generation_activation': activation, 'packed_parent_approval': reference('approval.json', approval),
            'prepared_manifest': prepared, 'baseline_execution': baseline}
    plan = {'status': 'parent_approved_experimental_fragment_training',
            'study_id': 'experimental_fragments_v1', 'gpu_continuation_authorized': True,
            'implementation_sha256': trainer.ADAPTER_SHA, 'output': str(trainer.RUN / 'train'),
            'max_updates_this_run': 200, 'learning_rate': 1e-5, 'resource_mode': trainer.PACKED_MODE,
            'gpu_name': 'NVIDIA H200', 'prepared_manifest_sha256': prepared['sha256'],
            'baseline_execution_sha256': baseline['sha256'], 'refs': refs}

    assert trainer.validate(plan, packed=True) == Path(resume['path'])
    with pytest.raises(ValueError, match='Standalone utilization'):
        trainer.validate(plan)
    refs['packed_parent_approval'] = reference('approval.json', dict(approval, attempt_ids=packed.packed_attempts({})[:1]))
    with pytest.raises(ValueError, match='Explicit packed resource'):
        trainer.validate(plan, packed=True)
    latest = reference('latest.json', dict(receipt, update=75))
    refs['pilot_resume_receipt'] = resume
    refs['resume_receipt'] = latest
    stopped = {
        'job_id': 42, 'checkpoint_update': 75, 'checkpoint_receipt_sha256': latest['sha256'],
        'checkpoint_state_sha256': state['sha256'], 'final_adapter_selected': False,
        'pristine_seed17': {'full_simulation_calls': 0, 'generated_structures': 0},
        'pristine_seed23': {'worker_started': False},
    }
    refs['prior_packed_result'] = reference('stopped.json', stopped)
    refs['parent_resume_review'] = reference('latest-review.json', {
        'status': 'parent_verified_exact_packed_resume', 'source_job_id': 42, 'update': 75,
        'resume_receipt_sha256': latest['sha256'], 'resume_state_sha256': state['sha256'],
        'final_selection_available': False,
    })
    recovery_approval = dict(approval, packed_recovery_of_job_id=42, resume_update=75,
                             resume_receipt_sha256=latest['sha256'],
                             prior_packed_result_sha256=refs['prior_packed_result']['sha256'],
                             parent_resume_review_sha256=refs['parent_resume_review']['sha256'])
    refs['packed_parent_approval'] = reference('approval.json', recovery_approval)
    plan.update(packed_recovery_of_job_id=42, resume_update=75, output=str(trainer.PACKED_RECOVERY_RUN / 'train'))
    assert trainer.validate(plan, packed=True) == Path(latest['path'])
    refs['prior_packed_result'] = reference('stopped.json', dict(stopped, checkpoint_update=50))
    with pytest.raises(ValueError, match='parent-reviewed latest checkpoint'):
        trainer.validate(plan, packed=True)


def test_generation_manifest_must_bind_deferred_native_import(packed, monkeypatch, tmp_path):
    def ref(path):
        return {'path': str(path), 'sha256': packed.sha(path)}

    snapshot = tmp_path / 'snapshot'
    runner = snapshot / 'scripts/run_experimental_generation.py'
    runner.parent.mkdir(parents=True)
    runner.touch()
    source_manifest = snapshot / 'SHA256SUMS'
    source_manifest.write_text(f'{packed.sha(runner)}  {runner.relative_to(snapshot)}\n')
    input_path = tmp_path / 'input.cif'
    input_path.touch()
    receipt = tmp_path / 'receipt.json'
    receipt.write_text(json.dumps({'status': 'passed', 'input_sha256': packed.sha(input_path)}))
    generation_plan = tmp_path / 'plan.json'
    generation_plan.write_text('{}')
    monkeypatch.setattr(packed, 'PLAN_SHA', packed.sha(generation_plan))
    monkeypatch.setattr(packed, 'INPUT_RECEIPT_SHA', packed.sha(receipt))
    activation = {
        'status': 'parent_approved_supplementary_generation',
        'study_id': 'experimental_fragments_v1',
        'generation_plan_sha256': packed.PLAN_SHA, 'approved_models': ['pristine_RFD4'],
        'approved_attempt_ids': packed.packed_attempts({}), 'output_root': str(packed.GEN_OUTPUT),
        'sampling': {'RFD4_steps': 60, 'RFD4_network_passes': 180, 'RFD3NA_steps': 200,
                     'samples': 1, 'low_memory_mode': False},
        'prepared_inputs': {packed.INPUT_ID: {'prepared': str(tmp_path), 'receipt': ref(receipt)}},
        'backends': {'rfd4': {'source': 'outputs/tools/rfd4-db115afc', 'bundle': 'checkpoints/joint-codesign/rfd4',
                             'minimum_GPU_bytes': 140_000_000_000, 'source_snapshot': str(snapshot),
                             'pinned_files': [ref(runner)]}},
    }
    activation_path = tmp_path / 'activation.json'
    activation_path.write_text(json.dumps(activation))
    refs = {'generation_plan': ref(generation_plan), 'generation_activation': ref(activation_path),
            'generation_source_manifest': ref(source_manifest), 'generation_runner': ref(runner)}
    with pytest.raises(ValueError, match='native runtime invariance dependency'):
        packed.verify_generation({'refs': refs})

    dependency = snapshot / packed.GENERATION_INVARIANCE
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes((Path(__file__).parents[1] / packed.GENERATION_INVARIANCE).read_bytes())
    with source_manifest.open('a') as manifest:
        manifest.write(f'{packed.sha(dependency)}  {dependency.relative_to(snapshot)}\n')
    activation['backends']['rfd4']['pinned_files'].append(ref(dependency))
    activation_path.write_text(json.dumps(activation))
    refs.update(generation_activation=ref(activation_path), generation_source_manifest=ref(source_manifest))
    assert packed.verify_generation({'refs': refs})[:2] == (snapshot, runner)


def test_packed_recovery_retains_completed_draw_and_runs_only_remaining(packed, tmp_path):
    trainer = importlib.import_module('run_experimental_rfd4_continuation')
    seed17, seed23 = trainer.PACKED_ATTEMPTS
    structure = tmp_path / 'draw.cif'
    structure.write_text('retained')

    def reference(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return {'path': str(path), 'sha256': trainer.sha(path)}

    digest = trainer.sha(structure)
    done = reference('first.json', {'attempt_id': seed17, 'valid': True, 'structure_sha256': digest})
    stopped = reference('second.json', {'attempt_id': seed23, 'valid': False})
    plan = {'remaining_attempt_ids': [seed23], 'refs': {
        'retained_pristine_17_attempt': done,
        'retained_pristine_17_structure': {'path': str(structure), 'sha256': digest},
        'unfinished_pristine_23_attempt': stopped,
    }}
    prior = {
        'pristine_seed17': {'valid': True, 'full_simulation_calls': 1,
                           'attempt_receipt_sha256': done['sha256'], 'structure_sha256': digest},
        'pristine_seed23': {'worker_started': True, 'full_simulation_observed': False,
                           'generated_structures': 0, 'attempt_receipt_sha256': stopped['sha256']},
    }
    trainer.verify_prior_draws(plan, prior)
    plan['remaining_attempt_ids'] = [seed17, seed23]
    with pytest.raises(ValueError, match='cannot repeat a sampled'):
        trainer.verify_prior_draws(plan, prior)


def test_low_utilization_requires_persistence_and_verified_checkpoint(packed, tmp_path):
    assert not packed.utilization_low([60] * 9)
    assert packed.utilization_low([60] * 10)
    assert not packed.utilization_low([93, 71, 60, 71, 70, 80, 73, 83, 88, 73])
    assert packed.utilization_low([76, 50] * 8)
    assert not packed.utilization_low([75] * 15)
    initial = tmp_path / 'pilot/receipt.json'
    train = tmp_path / 'train'
    for update in [50, 75]:
        folder = train / f'checkpoint-{update:04d}'
        folder.mkdir(parents=True, exist_ok=True)
        state = folder / 'state.pt'
        state.write_text('complete')
        receipt = {'update': update, 'resume_supported': True, 'state_sha256': packed.sha(state)}
        (folder / 'receipt.json').write_text(json.dumps(receipt))
    (train / 'checkpoint-0075/state.pt').write_text('incomplete')
    assert packed.latest_checkpoint(train, initial, 25) == (train / 'checkpoint-0050/receipt.json', 50)
    assert packed.latest_checkpoint(tmp_path / 'empty', initial, 75) == (initial, 75)


def test_gpu_telemetry_filters_device_and_partial_lines(packed, tmp_path):
    log = tmp_path / 'gpu.csv'
    log.write_text('timestamp, uuid, utilization.gpu [%], memory.used [MiB]\n'
                   '2026/12/03 10:00:00.000, GPU-a, 81 %, 1024 MiB\n'
                   '2026/12/03 10:00:02.000, GPU-b, 3 %, 0 MiB\n'
                   '2026/12/03 10:00:04.000, GPU-a, 70 %,')
    assert list(packed.gpu_rows(log, 'GPU-a')) == [('2026/12/03 10:00:00.000', 81)]

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('msa_array', Path(__file__).parents[1] / 'scripts/hpc/run_boltz_msa_array_case.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_mapping_rejects_redraw_or_missing_case():
    ids = [f'case_{i}' for i in range(48)]
    manifest = {'cases': [{'case_id': module.PILOT}] + [{'case_id': x} for x in ids]}
    assert len(module.mapping({'cases': ids}, manifest)) == 49
    with pytest.raises(ValueError):module.mapping({'cases': [module.PILOT] + ids[1:]}, manifest)
    with pytest.raises(ValueError):module.mapping({'cases': ids[:-1]}, manifest)


def test_durable_claim_preserves_failure_and_existing_execution(tmp_path):
    assert module.claim(tmp_path, {'case_id': 'one'})
    assert not module.claim(tmp_path, {'case_id': 'one'})
    assert json.loads((tmp_path / 'failed_process.json').read_text())['status'] == 'dispatch_started_without_completion'
    other = tmp_path / 'other'; other.mkdir()
    (other / 'execution.json').write_text('{"status":"failed"}')
    assert not module.claim(other, {'case_id': 'two'})


def test_scheduler_success_requires_artifacts(tmp_path):
    (tmp_path / 'execution.json').write_text('{"status":"completed","artifacts":{}}')
    assert not module.completed(tmp_path)


def test_calibration_rejects_foreign_model_even_with_outputs(tmp_path, monkeypatch):
    expected = {'input_sha256': 'input', 'prepared_receipt_sha256': 'prepared',
                'native_msa_gate_sha256': 'gate', 'settings_sha256': 'settings',
                'seed': 17, 'sample_rank': 0, 'worker_sha256': 'worker',
                'checkpoint_sha256': 'checkpoint', 'slurm_job_id': '56955285',
                'condition': 'TRAIN-only-protein-MSA-calibration; separate from frozen no-MSA v1',
                'core_model_modified': False}
    receipt = {k: v for k, v in expected.items() if k not in ('worker_sha256', 'checkpoint_sha256')}
    receipt.update(source_sha256={'offline_runner': 'worker'}, cache={'checkpoint_sha256': 'foreign'})
    path = tmp_path / 'execution.json'; path.write_text(json.dumps(receipt))
    monkeypatch.setattr(module, 'completed', lambda folder: True)
    plan = {'calibration_root': str(tmp_path), 'calibration_execution_identity': expected}
    with pytest.raises(ValueError, match='checkpoint'):module.calibration_identity(plan)
    receipt['cache']['checkpoint_sha256'] = 'checkpoint'; path.write_text(json.dumps(receipt))
    assert module.calibration_identity(plan) == module.sha(path)
    for key, wrong in [('slurm_job_id', 'substitute-draw'), ('condition', 'different-condition'),
                       ('core_model_modified', True), ('core_model_modified', None),
                       ('core_model_modified', 0)]:
        altered = {**receipt, key: wrong}; path.write_text(json.dumps(altered))
        with pytest.raises(ValueError):module.calibration_identity(plan)

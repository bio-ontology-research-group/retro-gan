import importlib.util
import json
import pytest
from pathlib import Path

spec = importlib.util.spec_from_file_location('boltz_outcomes', Path(__file__).parents[1] / 'scripts/report_boltz_panel_outcomes.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_missing_interrupted_and_false_completed_keep_denominator(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json'
    rows = [{'case_id': n, 'split': 'train', 'input_sha256': 'input'} for n in ['absent', 'interrupted', 'false_completed', 'failed']]
    rows += [{'case_id': f'extra_{i}', 'split': 'train', 'input_sha256': 'input'} for i in range(45)]
    manifest.write_text(json.dumps({'cases': rows}))
    monkeypatch.setattr(m, 'EXPECTED_MANIFEST_SHA256', m.sha(manifest))
    policy = tmp_path / 'policy.json'
    policy.write_text('{}')
    monkeypatch.setattr(m, 'EXPECTED_POLICY_SHA256', m.sha(policy))
    for name, status in [('interrupted', 'running'), ('false_completed', 'completed'), ('failed', 'failed')]:
        folder = tmp_path / 'cases' / name
        folder.mkdir(parents=True)
        (folder / 'execution.json').write_text(json.dumps({'status': status, 'input_sha256': 'input', 'artifacts': {}, **identity()}))
    r = m.summarize(manifest, tmp_path, policy, 0)
    assert r['expected_cases'] == 49
    assert r['prediction_counts'] == {'not_started': 46, 'interrupted_or_unfinished': 1, 'artifact_verification_failed': 1, 'worker_failed': 1}
    assert r['qualified_counts'] == {'train': 0, 'validation': 0}
    assert r['assessment_counts'] == {'missing': 49}


def test_completed_quality_label_requires_matching_policy_and_structure(tmp_path, monkeypatch):
    cid = 'case1'
    manifest = tmp_path / 'manifest.json'
    rows = [{'case_id': cid, 'split': 'validation', 'input_sha256': 'input'}] + [{'case_id': f'extra_{i}', 'split': 'train', 'input_sha256': 'input'} for i in range(48)]
    manifest.write_text(json.dumps({'cases': rows}))
    monkeypatch.setattr(m, 'EXPECTED_MANIFEST_SHA256', m.sha(manifest))
    policy = tmp_path / 'policy.json';policy.write_text('{}')
    monkeypatch.setattr(m, 'EXPECTED_POLICY_SHA256', m.sha(policy))
    folder = tmp_path / 'cases' / cid
    base = f'boltz_results_{cid}/predictions/{cid}/'
    artifacts = {}
    for name in [cid + '_model_0.cif', 'confidence_' + cid + '_model_0.json', 'plddt_' + cid + '_model_0.npz']:
        p = folder / base / name;p.parent.mkdir(parents=True, exist_ok=True);p.write_text('fixture');artifacts[base + name] = {'sha256': m.sha(p)}
    (folder / 'execution.json').write_text(json.dumps({'status': 'completed', 'input_sha256': 'input', 'artifacts': artifacts, **identity()}))
    a = {'status': 'assessed', 'policy_sha256': m.sha(policy), 'expected_input_sha256': 'input', 'input_structure_sha256': m.sha(folder / base / (cid + '_model_0.cif')), 'quality_gate': {'joint_quality_pass': True, 'failure_reasons': []}}
    (folder / 'quality_assessment.json').write_text(json.dumps(a))
    assert m.summarize(manifest, tmp_path, policy, 0)['qualified_counts']['validation'] == 1
    a['policy_sha256'] = 'tampered';(folder / 'quality_assessment.json').write_text(json.dumps(a))
    r = m.summarize(manifest, tmp_path, policy, 0)
    assert r['qualified_counts']['validation'] == 0
    assert r['assessment_counts'] == {'identity_failed': 1, 'missing': 48}

    # Valid-looking completed artifacts cannot qualify with foreign settings/model.
    a['policy_sha256'] = m.sha(policy)
    (folder / 'quality_assessment.json').write_text(json.dumps(a))
    execution = json.loads((folder / 'execution.json').read_text())
    for field in ['settings_sha256', 'source_sha256', 'checkpoint_sha256']:
        wrong = json.loads(json.dumps(execution))
        if field == 'checkpoint_sha256':
            wrong['cache'][field] = 'foreign'
        else:
            wrong[field] = 'foreign'
        (folder / 'execution.json').write_text(json.dumps(wrong))
        r = m.summarize(manifest, tmp_path, policy, 0)
        assert r['expected_cases'] == 49
        assert r['prediction_counts']['execution_identity_failed'] == 1
        assert r['qualified_counts']['validation'] == 0
        assert r['cases'][0]['identity_failure_fields'] == [field]


def identity():
    return {'settings_sha256': m.EXPECTED_SETTINGS_SHA256, 'source_sha256': m.EXPECTED_SOURCE_SHA256, 'cache': {'checkpoint_sha256': m.EXPECTED_CHECKPOINT_SHA256}}


def test_wrong_or_truncated_manifest_cannot_claim_frozen_denominator(tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json';manifest.write_text('{"cases": []}')
    policy = tmp_path / 'policy.json';policy.write_text('{}')
    with pytest.raises(ValueError, match='differs'):
        m.summarize(manifest, tmp_path, policy, 1)
    monkeypatch.setattr(m, 'EXPECTED_MANIFEST_SHA256', m.sha(manifest))
    monkeypatch.setattr(m, 'EXPECTED_POLICY_SHA256', m.sha(policy))
    with pytest.raises(ValueError, match='exactly49'):
        m.summarize(manifest, tmp_path, policy, 1)

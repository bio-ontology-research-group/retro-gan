import importlib
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def finalizer(monkeypatch):
    scripts = Path(__file__).parents[1] / 'scripts'
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.syspath_prepend(str(scripts / 'hpc'))
    return importlib.import_module('finalize_experimental_rfd4_checkpoint')


@pytest.mark.parametrize('phase', ['export', 'reload'])
def test_pending_finalization_cannot_export_or_reload(finalizer, monkeypatch, tmp_path, phase):
    source = Path(finalizer.__file__)
    manifest = tmp_path / 'SHA256SUMS'
    manifest.touch()
    plan = tmp_path / 'pending.json'
    plan.write_text(json.dumps({
        'status': 'pending_checkpoint200_finalization_review',
        'refs': {'finalizer': finalizer.ref(source), 'source_manifest': finalizer.ref(manifest)},
    }))
    monkeypatch.setattr(sys, 'argv', ['finalizer', '--phase', phase, '--plan', str(plan),
                                   '--plan-sha256', finalizer.file_sha(plan)])
    with pytest.raises(ValueError, match='recovery has not been activated'):
        finalizer.main()


def test_read_only_check_does_not_publish_finalization(finalizer, monkeypatch, tmp_path, capsys):
    source = Path(finalizer.__file__)
    manifest = tmp_path / 'SHA256SUMS'
    manifest.touch()
    plan = tmp_path / 'pending.json'
    plan.write_text(json.dumps({
        'status': 'pending_checkpoint200_finalization_review',
        'refs': {'finalizer': finalizer.ref(source), 'source_manifest': finalizer.ref(manifest)},
    }))
    monkeypatch.setattr(finalizer, 'cpu_evidence', lambda _: ({}, {'update': 200, 'best_step': 200}, [], 'checkpoint'))
    monkeypatch.setattr(finalizer, 'STATE_OUTPUT', tmp_path / 'export')
    monkeypatch.setattr(finalizer, 'FINAL_OUTPUT', tmp_path / 'final-scientific')
    monkeypatch.setattr(sys, 'argv', ['finalizer', '--phase', 'check', '--plan', str(plan),
                                   '--plan-sha256', finalizer.file_sha(plan)])
    finalizer.main()
    assert json.loads(capsys.readouterr().out)['status'] == 'checkpoint200_export_inputs_verified'
    assert not finalizer.STATE_OUTPUT.exists() and not finalizer.FINAL_OUTPUT.exists()

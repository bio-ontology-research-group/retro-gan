import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "scripts/hpc"))
import run_experimental_rfd4_generation_pool as pool


@pytest.mark.parametrize("failure_code", [4, 0])
def test_failure_drains_existing_worker_without_admitting_pending(tmp_path, monkeypatch, failure_code):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setattr(pool, "SHORT_TMP_ROOT", tmp_path / "short")
    (tmp_path / "short").mkdir()
    root = tmp_path / "attempts"
    activation = tmp_path / "activation.json"
    activation.write_text(json.dumps({"backends": {"rfd4": {"source_snapshot": "snapshot"}}}))
    monkeypatch.setattr(pool.os, "sched_getaffinity", lambda _: set(range(16)))
    monkeypatch.setattr(pool.os, "sched_setaffinity", lambda *_: None)
    monkeypatch.setattr(pool, "environment", lambda *_: {})
    monkeypatch.setattr(pool, "short_tmp", lambda path: path)
    monkeypatch.setattr(pool, "gpu_rows", lambda *_: [])
    monkeypatch.setattr(pool.time, "sleep", lambda _: None)

    def driver(argv, **_):
        Path(argv[argv.index("--output") + 1]).write_text('{"GPU_UUID":"mock"}')

    launched = []
    terminated = []

    class Process:
        def __init__(self, ident):
            self.ident = ident
            self.polls = 0
            self.returncode = None

        def poll(self):
            self.polls += 1
            if self.ident != "monitor" and (self.ident == "fails" or self.polls == 2):
                self.returncode = failure_code if self.ident == "fails" else 0
                attempt = pool.attempt_path(root, self.ident)
                attempt.mkdir(parents=True)
                (attempt / "attempt.json").write_text(json.dumps({"valid": self.ident == "finishes"}))
            return self.returncode

    def popen(argv, **_):
        ident = argv[argv.index("--attempt-id") + 1] if "--attempt-id" in argv else "monitor"
        launched.append(ident)
        return Process(ident)

    monkeypatch.setattr(pool.subprocess, "run", driver)
    monkeypatch.setattr(pool.subprocess, "Popen", popen)
    monkeypatch.setattr(pool, "terminate", lambda children: terminated.extend(p.ident for p in children))
    ids = ["fails", "finishes", "pending"]
    plan = {"workers": 2, "cpus": 16, "attempt_ids": ids}
    paths = dict(pristine_activation=activation, driver_preflight=Path("preflight.py"),
                 generation_plan=Path("plan.json"))

    assert pool.run(plan, paths, root, dict.fromkeys(ids, activation)) == 1
    assert launched == ["monitor", "fails", "finishes"]
    assert terminated == ["monitor"]
    report = pool.read(tmp_path / "work/experimental-fragments/generation-pool/test/pool-result.json")
    assert report["status"] == "child_failure_admission_stopped"
    assert report["drain_status"] == "children_drained"
    assert {ident: result["status"] for ident, result in report["attempts"].items()} == {
        "fails": "started_failed", "finishes": "valid", "pending": "not_started"}
    assert report["attempts"]["fails"]["receipt_sha256"]
    assert report["attempts"]["finishes"]["receipt_sha256"]
    assert report["attempts"]["pending"]["receipt_sha256"] is None

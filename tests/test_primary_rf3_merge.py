import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/hpc"))
import merge_primary_rf3_assessments as primary


@pytest.fixture
def config():
    return primary.load(Path("configs/hpc/rf3_primary_fixed104_merge_v1.proposal.json"))


def test_pending_counts(config):
    result = primary.merge(config)
    assert result["status"] == "partial"
    assert len(result["cases"]) == 104
    assert sum(row["registered"] for row in result["by_condition"].values()) == 33
    assert sum(row["assessed"] for row in result["by_condition"].values()) == 0
    for expected, count in [
        ("awaiting_assessment", 33), ("awaiting_native_preparation", 19),
        ("primary_adaptation_unavailable", 24), ("unavailable_sequences", 28),
    ]:
        assert sum(row["status"] == expected for row in result["cases"]) == count


def test_duplicate_batch(config):
    config["batches"].append(config["batches"][0])
    with pytest.raises(ValueError, match="Duplicate case assignment"):
        primary.merge(config)


def test_stale_assessment_report_hash(config, tmp_path):
    report = tmp_path / "report.json"
    report.write_text("{}")
    config["batches"][0]["assessment_report"] = {"path": str(report), "sha256": primary.sha(report)}
    report.write_text('{"changed": true}')
    with pytest.raises(ValueError, match="Artifact identity changed"):
        primary.merge(config)


def test_rehashed_changed_spine_is_rejected(config, tmp_path):
    ledger = primary.load(Path(config["ledger"]["path"]))
    ledger["cases"][0]["design_id"] += ":changed"
    alternate = tmp_path / "ledger.json"
    alternate.write_text(json.dumps(ledger))
    config["ledger"] = {"path": str(alternate), "sha256": primary.sha(alternate)}
    with pytest.raises(ValueError, match="frozen primary"):
        primary.merge(config)


def test_terminal_failure_is_bound_to_exact_array_task(config, tmp_path):
    batch = config["batches"][0]
    first = primary.load(primary.verify_ref(batch["plan"]))["cases"][0]["design_id"]
    accounting = tmp_path / "accounting.txt"
    accounting.write_text(f"{batch['gpu_job_id']}_0|FAILED|1:0\n")
    batch["scheduler_accounting"] = {"path": str(accounting), "sha256": primary.sha(accounting)}
    pending = primary.merge(config)
    case = next(row for row in pending["cases"] if row["design_id"] == first)
    assert case["status"] == "awaiting_assessment"
    assert case["scheduler"]["state"] == "FAILED"

    cases = primary.load(primary.verify_ref(batch["plan"]))["cases"]
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "plan_sha256": batch["plan"]["sha256"], "status": "finished_all_planned_accounted",
        "fixed_subset_denominator": 104, "planned_cases": len(cases),
        "cases": [{"design_id": case["design_id"], "status": "prediction_missing"} for case in cases],
    }))
    batch["assessment_report"] = {"path": str(report), "sha256": primary.sha(report)}
    result = primary.merge(config)
    assert result["status"] == "partial"
    failures = [row for row in result["cases"] if row["status"] == "terminal_prediction_failure"]
    assert [row["design_id"] for row in failures] == [first]


def test_missing_without_scheduler_evidence_is_unresolved(config, tmp_path):
    batch = config["batches"][0]
    cases = primary.load(primary.verify_ref(batch["plan"]))["cases"]
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "plan_sha256": batch["plan"]["sha256"], "status": "finished_all_planned_accounted",
        "fixed_subset_denominator": 104, "planned_cases": len(cases),
        "cases": [{"design_id": case["design_id"], "status": "prediction_missing"} for case in cases],
    }))
    batch["assessment_report"] = {"path": str(report), "sha256": primary.sha(report)}
    result = primary.merge(config)
    assert result["status"] == "partial"
    assert sum(row["missing"] for row in result["by_condition"].values()) == len(cases)
    assert sum(row["failed"] for row in result["by_condition"].values()) == 0


def test_latest_can_fill_missing_sequences_only(config, tmp_path):
    ledger = primary.load(primary.verify_ref(config["ledger"]))
    row = next(row for row in ledger["cases"] if row["status"] == primary.UNAVAILABLE)
    row.update(status=primary.READY, source_valid=True,
               sequence_hashes={k: v or "a" * 64 for k, v in row["sequence_hashes"].items()},
               input={"path": "future/input.json", "sha256": "b" * 64}, commands={"predict": ["future"]})
    latest = tmp_path / "latest.json"
    latest.write_text(json.dumps(ledger))
    config["latest_ledger"] = {"path": str(latest), "sha256": primary.sha(latest)}
    result = primary.merge(config)
    assert next(r for r in result["cases"] if r["design_id"] == row["design_id"])["status"] == "awaiting_native_preparation"
    row["case_id"] += "_foreign"
    latest.write_text(json.dumps(ledger))
    config["latest_ledger"]["sha256"] = primary.sha(latest)
    with pytest.raises(ValueError, match="fixed case identity"):
        primary.merge(config)


def test_scheduler_cannot_override_verified_assessment():
    failed = {"job_id": "123_0", "state": "FAILED", "exit_code": "1:0"}
    outcome = {"status": "assessed"}
    primary.attach_scheduler(outcome, failed, {"path": "sacct.txt"})
    assert outcome["status"] == "assessed"
    assert outcome["scheduler"] == failed


def test_completed_requires_explicit_missing_observation():
    completed = {"job_id": "123_0", "state": "COMPLETED", "exit_code": "0:0"}
    pending = {"status": "awaiting_assessment"}
    missing = {"status": "prediction_missing"}
    primary.attach_scheduler(pending, completed, {})
    primary.attach_scheduler(missing, completed, {})
    assert pending["status"] == "awaiting_assessment"
    assert missing["status"] == "terminal_prediction_missing"

    incomplete = {"status": "prediction_failed_or_incomplete"}
    integrity_failure = {"status": "integrity_or_assessment_failure"}
    primary.attach_scheduler(incomplete, completed, {})
    primary.attach_scheduler(integrity_failure, completed, {})
    assert incomplete["status"] == "terminal_prediction_failure"
    assert integrity_failure["status"] == "integrity_or_assessment_failure"


@pytest.mark.parametrize("key,value", [("task", 2), ("command", ["python", "different.py"]), ("slurm_job_id", "other")])
def test_array_attempt_binds_task_command_and_job(key, value):
    batch = {"gpu_job_id": "123", "plan": {"sha256": "plan"}}
    attempt = {"design_id": "row", "status": "completed", "task": 0, "command": ["python", "predict.py"],
               "slurm_job_id": "456", "slurm_array_job_id": "123", "plan_sha256": "plan", "execution_sha256": "run"}
    execution = {"slurm_job_id": "456"}
    primary.verify_array_attempt(attempt, execution, batch, 0, "row", ["predict.py"], "run")
    attempt[key] = value
    with pytest.raises(ValueError, match="bound array attempt"):
        primary.verify_array_attempt(attempt, execution, batch, 0, "row", ["predict.py"], "run")

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def cohort(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts/hpc"))
    runner = importlib.import_module("merge_supplementary_rf3_assessments")
    helpers = importlib.import_module("run_rf3_fixed_panel_case")

    def artifact(name, content):
        path = tmp_path / name
        path.write_text(json.dumps(content))
        return {"path": str(path), "sha256": helpers.sha(path)}

    rows = [
        {"design_id": str(index), "source_kind": runner.OBSERVED if index < 5 else runner.GENERATED,
         "status": "source_pending", "prediction_seed": 17, "steps": 50, "recycles": 10,
         "samples": 1, "MSA": False, "templates": False, "coordinates_as_input": False}
        for index in range(45)
    ]
    rows[0]["status"] = "already_registered_for_prediction"
    rows[5]["status"] = "source_failed"
    rows[6]["status"] = "source_unavailable"
    protocol = artifact("protocol", {})
    ledger = {key: protocol for key in ("generation_plan", "fragment_manifest", "settings")}
    metadata = {"mode": "joint", "case_id": "case", "evaluation_group": "group",
                "source_partition": "eval", "condition": "adapted"}
    ledger["generation_plan"] = artifact("generation", {
        "refolding_rows": rows,
        "paired_rows": [{"design_id": row["design_id"], **metadata} for row in rows[5:]],
        "observed_controls": [{"design_id": row["design_id"], **metadata} for row in rows[:5]],
    })
    original = artifact("ledger", {**ledger, "cases": rows})
    monkeypatch.setattr(runner, "SUPPLEMENTARY_LEDGER_SHA", original["sha256"])
    monkeypatch.setattr(runner, "plan", lambda path, digest: json.loads(path.read_text()))
    monkeypatch.setattr(runner, "case_identity", lambda case: (tmp_path / case["design_id"], {}))
    prediction = artifact("prediction", {
        "cases": [{"design_id": "0", "ledger_row": {**rows[0], "reference": None}}],
        "ledger": original,
    })
    results = [{**row, "status": runner.OUTSIDE} for row in rows]
    results[0].update(status="prediction_missing",
                      reference_scope="observed_binary_fragment_accuracy_previously_exposed")
    report = {
        "prediction_array_job_id": 123, "prediction_plan": prediction, "cases": results,
        "status": "finished_all_planned_accounted", "fixed_denominator": 45,
        "fixed_observed_denominator": 5, "fixed_generated_denominator": 40,
        "prediction_batch_denominator": 1,
    }
    batch = {"prediction_array_job_id": 123, "prediction_plan": prediction,
             "assessment": artifact("report", report)}
    return runner, artifact, report, {
        "original_ledger": original, "latest_ledger": original, "batches": [batch],
    }


def test_partial_retains_pending_failed_and_unavailable(cohort):
    runner, _, _, config = cohort
    report = runner.merge(config)
    assert report["status"] == "partial_snapshot"
    assert report["counts_by_source_kind"] == {
        runner.OBSERVED: {"prediction_terminal_evidence_pending": 1, "source_pending": 4},
        runner.GENERATED: {"source_failed": 1, "source_unavailable": 1, "source_pending": 38},
    }
    assert report["generated_counts_by_condition_and_mode"]["adapted"]["joint"]["source_failed"] == 1
    assert report["cases"][5]["source_partition"] == "eval"
    config["batches"][0]["assessment"] = None
    assert runner.merge(config)["cases"][0]["status"] == "assessment_pending"


def test_rejects_overlapping_or_missing_batch(cohort):
    runner, artifact, _, config = cohort
    batch = config["batches"][0]
    second = json.loads(Path(batch["prediction_plan"]["path"]).read_text())
    config["batches"].append({**batch, "prediction_array_job_id": 456,
                              "prediction_plan": artifact("duplicate", {**second, "second": True}),
                              "assessment": None})
    with pytest.raises(ValueError, match="multiple batches"):
        runner.merge(config)
    config["batches"].clear()
    with pytest.raises(ValueError, match="Missing prediction batch"):
        runner.merge(config)


@pytest.mark.parametrize("change,match", [
    ("job", "assigned prediction batch"),
    ("missing", "row scope"),
    ("foreign", "row scope"),
    ("reference", "stale reference scope"),
])
def test_rejects_stale_or_misscoped_report(cohort, change, match):
    runner, artifact, report, config = cohort
    if change == "job":
        report["prediction_array_job_id"] = 456
    elif change == "missing":
        report["cases"].pop()
    elif change == "foreign":
        report["cases"][1]["status"] = "assessed"
    else:
        report["cases"][0]["reference_scope"] = "generated_scaffold_self_consistency"
    config["batches"][0]["assessment"] = artifact("altered", report)
    with pytest.raises(ValueError, match=match):
        runner.merge(config)


def test_missing_prediction_requires_terminal_scheduler_evidence(cohort):
    runner, artifact, _, config = cohort
    batch = config["batches"][0]
    unresolved = runner.merge(config)["cases"][0]
    assert unresolved["status"] == "prediction_terminal_evidence_pending"
    assert unresolved["assessment_status"] == "prediction_missing"
    record = {
        "prediction_array_job_id": 123, "prediction_plan": batch["prediction_plan"],
        "tasks": [{"task": 0, "job_id": "123_0", "state": "RUNNING"}],
    }
    batch["terminal_evidence"] = artifact("running", record)
    with pytest.raises(ValueError, match="nonterminal"):
        runner.merge(config)
    record["tasks"][0]["state"] = "TIMEOUT"
    batch["terminal_evidence"] = artifact("ended", record)
    resolved = runner.merge(config)["cases"][0]
    assert resolved["status"] == "prediction_missing"
    assert resolved["scheduler_terminal_state"] == "TIMEOUT"
    record["tasks"][0]["state"] = "COMPLETED"
    batch["terminal_evidence"] = artifact("completed", record)
    assert runner.merge(config)["cases"][0]["status"] == "prediction_missing"
    batch["assessment"] = None
    awaiting = runner.merge(config)["cases"][0]
    assert awaiting["status"] == "assessment_pending"
    assert awaiting["scheduler_terminal_state"] == "COMPLETED"


@pytest.mark.parametrize("wrong_key", ["prediction_sha256", "execution_sha256"])
def test_assessed_result_verifies_actual_prediction_and_execution(cohort, monkeypatch, tmp_path, wrong_key):
    runner, artifact, report, config = cohort
    assessor = importlib.import_module("assess_supplementary_rf3_panel")
    batch = config["batches"][0]
    plan = json.loads(Path(batch["prediction_plan"]["path"]).read_text())
    reference = artifact("observed", {"reference": True})
    plan["cases"][0]["ledger_row"]["provenance"] = {
        "observed_atoms": reference, "binary_reference": reference,
    }
    batch["prediction_plan"] = artifact("bound_plan", plan)
    report["prediction_plan"] = batch["prediction_plan"]
    actual_structure = tmp_path / "actual_prediction.cif"
    actual_structure.write_text("actual prediction")
    calls = []

    def checked_prediction(case, task, job, plan_sha, settings, output, prepared):
        calls.append((task, job, plan_sha))
        return actual_structure, "actual execution digest"

    monkeypatch.setattr(assessor, "verify_prediction", checked_prediction)
    report["cases"][0].update(
        status="assessed", prediction_sha256=runner.sha(actual_structure),
        execution_sha256="actual execution digest",
        comparison={"primary_accuracy_eligible": True},
        reference={"scope": report["cases"][0]["reference_scope"],
                   "observed_atoms": reference, "binary_reference": reference},
    )
    batch["assessment"] = artifact("bound_result", report)
    batch["terminal_evidence"] = artifact("postwork_failure", {
        "prediction_array_job_id": 123, "prediction_plan": batch["prediction_plan"],
        "tasks": [{"task": 0, "job_id": "123_0", "state": "FAILED"}],
    })
    result = runner.merge(config)["cases"][0]
    assert result["status"] == "assessed"
    assert result["scheduler_terminal_state"] == "FAILED"
    assert calls == [(0, "123", batch["prediction_plan"]["sha256"])]
    report["cases"][0][wrong_key] = "wrong digest"
    batch["assessment"] = artifact("wrong_result", report)
    with pytest.raises(ValueError, match="differs from the actual artifact"):
        runner.merge(config)



def test_rejects_changed_refolding_parameters(cohort):
    runner, artifact, _, config = cohort
    changed = json.loads(Path(config["latest_ledger"]["path"]).read_text())
    changed["cases"][0]["MSA"] = True
    config["latest_ledger"] = artifact("changed_settings", changed)
    with pytest.raises(ValueError, match="changed the fixed cohort"):
        runner.merge(config)

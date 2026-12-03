#!/usr/bin/env python3
"""Reconcile receipts for the fixed 104-case primary RF3 panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

from run_rf3_fixed_panel_case import case_identity, completed_execution, load, sha, verify_ref

LEDGER_SHA = "b9b3c3cf041d31a3854c4077d67e0343382ee3a8ce772f23a0849ebba612e385"
PLAN_SHA = "45cbe50a7ce1355ac27b0658041c85310af7859485f3ab7f3dbc4099e4f6a812"
UNAVAILABLE = "unavailable_sequences"
REGISTERED = "existing_prediction_registered_no_new_attempt"
READY = "ready_for_native_CPU_preparation"
FAILURE_OBSERVATIONS = {"prediction_failed_or_incomplete", "integrity_or_assessment_failure",
                        "prediction_missing"}
SLURM_FAILURES = {"BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
                  "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT"}


def scheduler_records(receipt, allowed_ids):
    if not receipt:
        return {}
    rows = {}
    # sacct --allocations --noheader --parsable2 --format=JobID,State,ExitCode
    for line in verify_ref(receipt).read_text().splitlines():
        if not line.strip():
            continue
        job_id, state, exit_code = line.split("|")
        if job_id not in allowed_ids or job_id in rows:
            raise ValueError("Unexpected or duplicate scheduler job/task")
        rows[job_id] = {"job_id": job_id, "state": state.split()[0].rstrip("+"), "exit_code": exit_code}
    return rows


def attach_scheduler(outcome, record, receipt):
    if record is None:
        return
    outcome.update(scheduler=record, scheduler_accounting=receipt)
    if outcome["status"] not in FAILURE_OBSERVATIONS:
        return
    if record["state"] in SLURM_FAILURES:
        outcome["status"] = "terminal_prediction_failure"
    elif record["state"] == "COMPLETED":
        if outcome["status"] == "prediction_missing":
            outcome["status"] = "terminal_prediction_missing"
        elif outcome["status"] == "prediction_failed_or_incomplete":
            outcome["status"] = "terminal_prediction_failure"


def indexed(rows):
    by_id = {row["design_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate case assignment")
    return by_id


def assessed(output, prepared, prepared_sha, assessment_ref, settings, worker_sha, execution_sha=None):
    path = verify_ref(assessment_ref)
    execution_path = output / "execution.json"
    actual_execution_sha = sha(execution_path)
    execution = completed_execution(output, prepared, prepared_sha)
    assessment = load(path)
    if (path != output / "assessment.json" or assessment["status"] != "assessed"
            or assessment["identity"] != execution["identity"]
            or assessment["execution_sha256"] != actual_execution_sha
            or execution_sha not in (None, actual_execution_sha)
            or execution["settings"] != settings
            or execution["identity"]["checkpoint_sha256"] != settings["checkpoint_sha256"]
            or execution["identity"]["source"]["revision"] != settings["foundry_revision"]
            or execution["identity"]["source"]["wrapper_sha256"] != worker_sha):
        raise ValueError("Assessment, prediction or checkpoint identity mismatch")
    return {"status": "assessed", "assessment": assessment_ref, "execution_sha256": actual_execution_sha}


def batch_registration(batch):
    launch = load(verify_ref(batch["launch_receipt"]))
    if "submissions" in launch:
        gpu, cpu = launch["submissions"]
        if gpu["returncode"] != 0 or cpu["returncode"] != 0:
            raise ValueError("Failed submission")
        commands = gpu["command"], cpu["command"]
        jobs = gpu["stdout"].strip(), cpu["stdout"].strip()
    else:
        commands = launch["GPU_command"], launch["CPU_command"]
        jobs = str(launch["GPU_job_id"]), str(launch["CPU_job_id"])
    if (jobs != (batch["gpu_job_id"], batch["cpu_job_id"])
            or any(batch["plan"]["sha256"] not in command for command in commands)
            or f"--dependency=afterany:{jobs[0]}" not in commands[1]):
        raise ValueError("Array or dependent assessment launch identity mismatch")


def latest_cases(config, original, frozen):
    if not (latest_ref := config.get("latest_ledger")):
        return frozen
    plan_ref = original["planned_attempts"]
    if plan_ref["sha256"] != PLAN_SHA:
        raise ValueError("Expected the frozen source plan")
    verify_ref(plan_ref)
    latest = load(verify_ref(latest_ref))
    rows = indexed(latest["cases"])
    if rows.keys() != frozen.keys() or any(
        latest[key] != original[key] for key in ("fixed_subset_count", "planned_attempts", "settings", "worker")
    ):
        raise ValueError("Latest ledger changed the fixed cohort or evaluation protocol")
    for identity, old in frozen.items():
        row = rows[identity]
        fields = ("case_id", "condition", "mode", "evaluation_group", "reused_prediction")
        if any(row[field] != old[field] for field in fields) or (
            row["sequence_hashes"].keys() != old["sequence_hashes"].keys()
            or any(row["sequence_hashes"][polymer] != digest
                   for polymer, digest in old["sequence_hashes"].items() if digest is not None)
        ):
            raise ValueError("Latest ledger changed a fixed case identity or known sequence")
        if row != old and (
            old["status"] != UNAVAILABLE or row["status"] not in (UNAVAILABLE, READY)
            or row["status"] == READY and (
                not row["source_valid"] or not all(row["sequence_hashes"].values())
                or not row["input"] or not row["commands"]
            )
        ):
            raise ValueError("Latest ledger reassigned an existing case or lacks ready inputs")
    return rows


def verify_array_attempt(attempt, execution, batch, task, identity, command, digest):
    if (attempt["design_id"] != identity or attempt["status"] != "completed"
            or attempt["task"] != task or attempt["command"][1:] != command
            or not attempt["slurm_job_id"] or attempt["slurm_job_id"] != execution["slurm_job_id"]
            or str(attempt["slurm_array_job_id"]) != batch["gpu_job_id"]
            or attempt["plan_sha256"] != batch["plan"]["sha256"]
            or attempt["execution_sha256"] != digest):
        raise ValueError("Prediction does not belong to the bound array attempt")


def merge(config):
    ledger_ref = config["ledger"]
    if ledger_ref["sha256"] != LEDGER_SHA:
        raise ValueError("Expected the frozen primary 104-case ledger")
    ledger = load(verify_ref(ledger_ref))
    frozen = indexed(ledger["cases"])
    conditions = Counter(row["condition"] for row in frozen.values())
    if len(frozen) != 104 or set(conditions.values()) != {8}:
        raise ValueError("Primary panel denominator changed")
    canonical_cases = latest_cases(config, ledger, frozen)
    settings = load(verify_ref(ledger["settings"]))
    verify_ref(ledger["worker"])
    results = {}
    outputs = set()
    for batch in config["batches"]:
        batch_registration(batch)
        plan = load(verify_ref(batch["plan"]))
        cases = indexed(plan["cases"])
        if (plan["fixed_subset_count"] != 104 or plan["array_task_count"] != len(cases)
                or plan["source_plan_sha256"] != PLAN_SHA
                or plan["settings"] != ledger["settings"] or plan["native_worker"] != ledger["worker"]):
            raise ValueError("Batch does not use frozen RF3 settings and panel")
        observations = {}
        if report_ref := batch.get("assessment_report"):
            report = load(verify_ref(report_ref))
            observations = indexed(report["cases"])
            if (report["plan_sha256"] != batch["plan"]["sha256"]
                    or report["status"] != "finished_all_planned_accounted"
                    or report["fixed_subset_denominator"] != 104
                    or report["planned_cases"] != len(cases) or observations.keys() != cases.keys()):
                raise ValueError("Assessment report does not cover its bound batch")
        job_id = batch["gpu_job_id"]
        scheduler_ref = batch.get("scheduler_accounting")
        task_records = scheduler_records(scheduler_ref, {f"{job_id}_{task}" for task in range(len(cases))})
        for task, (identity, case) in enumerate(cases.items()):
            canonical = canonical_cases.get(identity)
            old = case["ledger_row"]
            if (canonical is None or old["design_id"] != identity
                    or any(old[key] != canonical[key] for key in ("condition", "mode", "sequence_hashes"))):
                raise ValueError("Batch case differs from frozen panel")
            reused = canonical["reused_prediction"]
            if canonical["status"] == REGISTERED:
                if (reused["array_plan"] != batch["plan"] or reused["launch_receipt"] != batch["launch_receipt"]
                        or str(reused["GPU_job_id"]) != batch["gpu_job_id"]):
                    raise ValueError("Previously registered prediction was reassigned")
            else:
                if canonical["status"] != READY or old != canonical:
                    raise ValueError("Unexpected new prediction assignment")
                batch_ledger = load(verify_ref(plan["ledger"]))
                if indexed(batch_ledger["cases"]).get(identity) != canonical:
                    raise ValueError("Batch ledger does not bind the newly assigned case")
            if identity in results:
                raise ValueError("Duplicate case assignment")
            command = old["commands"]["predict"]
            output = Path(command[command.index("--output") + 1])
            if output in outputs:
                raise ValueError("Conflicting prediction output")
            outputs.add(output)
            outcome = {"status": "awaiting_assessment"}
            if identity in observations:
                observed = observations[identity]
                status = observed["status"]
                if status == "assessed":
                    output, prepared = case_identity(case)
                    outcome = assessed(output, prepared, case["native_gate"]["prepared"]["sha256"],
                                       observed["assessment"], settings, ledger["worker"]["sha256"],
                                       observed["execution_sha256"])
                    attempt = load(output / "array_attempt.json")
                    verify_array_attempt(attempt, load(output / "execution.json"), batch, task, identity,
                                         command, outcome["execution_sha256"])
                elif status in FAILURE_OBSERVATIONS:
                    outcome = {"status": status, "record": observed}
                else:
                    raise ValueError("Unrecognized assessment status")
                outcome["assessment_report"] = report_ref
            attach_scheduler(outcome, task_records.get(f"{job_id}_{task}"), scheduler_ref)
            results[identity] = dict(outcome, gpu_job_id=job_id, cpu_job_id=batch["cpu_job_id"])

    singleton = config["singleton"]
    identity = singleton["design_id"]
    canonical = canonical_cases.get(identity)
    if canonical is None or canonical["status"] != REGISTERED or identity in results:
        raise ValueError("Singleton does not match frozen prediction assignment")
    binding = canonical["reused_prediction"]
    output = Path(binding["output"])
    if output in outputs or binding.get("array_plan") is not None:
        raise ValueError("Conflicting singleton prediction output")
    launch = load(verify_ref(binding["launch_receipt"]))
    if any(str(launch[key]) != str(binding[key]) for key in ("GPU_job_id", "CPU_job_id", "design_id")):
        raise ValueError("Singleton launch identity mismatch")
    outcome = {"status": "awaiting_assessment"}
    if singleton.get("assessment") and singleton.get("failure"):
        raise ValueError("Conflicting singleton outcome receipts")
    if receipt := singleton.get("assessment"):
        prepared = load(verify_ref(binding["prepared"]))
        verify_ref(binding["input"])
        if (prepared["identity"]["input_sha256"] != binding["input"]["sha256"]
                or prepared["identity"]["settings_sha256"] != ledger["settings"]["sha256"]):
            raise ValueError("Singleton preparation identity mismatch")
        outcome = assessed(output, prepared, binding["prepared"]["sha256"], receipt, settings, ledger["worker"]["sha256"])
        if str(load(output / "execution.json")["slurm_job_id"]) != str(binding["GPU_job_id"]):
            raise ValueError("Prediction does not belong to the bound singleton job")
    if receipt := singleton.get("failure"):
        failure = load(verify_ref(receipt))
        if (Path(receipt["path"]) != output / "assessment_status.json"
                or failure["status"] != "prediction_failed_or_incomplete" or failure["diagnostic_denominator"] != 1):
            raise ValueError("Singleton failure receipt mismatch")
        status = "prediction_missing" if failure.get("prediction_status") == "missing_prediction" else failure["status"]
        outcome = {"status": status, "failure": receipt}
    scheduler_ref = singleton.get("scheduler_accounting")
    scheduler = scheduler_records(scheduler_ref, {binding["GPU_job_id"]})
    attach_scheduler(outcome, scheduler.get(binding["GPU_job_id"]), scheduler_ref)
    results[identity] = dict(outcome, gpu_job_id=binding["GPU_job_id"], cpu_job_id=binding["CPU_job_id"])

    rows = []
    for identity, canonical in canonical_cases.items():
        source_status = canonical["status"]
        if identity not in results and source_status == REGISTERED:
            raise ValueError("Missing registered prediction assignment")
        outcome = results.get(identity, {"status": "awaiting_native_preparation" if source_status == READY else source_status})
        rows.append({"design_id": identity, "condition": canonical["condition"], **outcome})
    breakdown = {}
    for condition, count in conditions.items():
        subset = [row for row in rows if row["condition"] == condition]
        counts = Counter(row["status"] for row in subset)
        breakdown[condition] = {"planned": count, "registered": sum("gpu_job_id" in row for row in subset),
                                "assessed": counts["assessed"], "missing": counts["prediction_missing"] + counts["terminal_prediction_missing"],
                                "failed": counts["terminal_prediction_failure"],
                                "unavailable": counts["unavailable_sequences"] + counts["primary_adaptation_unavailable"],
                                "by_status": dict(counts)}
    unresolved = {"awaiting_native_preparation", "awaiting_assessment", "unavailable_sequences"} | FAILURE_OBSERVATIONS
    provenance = {"latest_ledger": config["latest_ledger"]} if config.get("latest_ledger") else {}
    return {**provenance, "status": "partial" if any(row["status"] in unresolved for row in rows) else "accounted",
            "fixed_subset_denominator": 104, "ledger": ledger_ref, "by_condition": breakdown, "cases": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = {"path": str(args.config), "sha256": args.config_sha256}
    result = {"config": config, **merge(load(verify_ref(config)))}
    with args.output.open("x") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()

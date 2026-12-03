#!/usr/bin/env python3
"""Reconcile terminal generation receipts and prepare only new frozen RF3 inputs."""

import argparse
from collections import Counter
from pathlib import Path

from prepare_experimental_generation import index
from prepare_joint_rf3_panel import commands, load, ref, reference_for, relative_artifact, sequence_payload, write
from prepare_supplementary_rf3_inputs import (
    BUNDLE, PLAN, PLAN_SHA, SETTINGS, SETTINGS_SHA, SNAPSHOT, SOURCE, WORKER, WORKER_SHA,
    checked, digest, structure_payload,
)
from run_experimental_generation import validate_plan


ORIGINAL_ARRAY_SHA = "10a6526c4a0851362626599cf56bfc93e445e59688995778765ead0cf2e26653"


def terminal_record(path, frozen, supervised_failures):
    attempt = load(path)
    identifier = attempt["attempt_id"]
    if (identifier not in frozen or path.parent.name != digest(identifier)[:20]
            or attempt["planned_attempts_sha256"] != PLAN_SHA
            or any(attempt.get(key) != value for key, value in frozen[identifier].items())):
        raise ValueError(f"Attempt differs from frozen generation plan: {path}")
    evidence = {"attempt": ref(path), "relocations": {}}
    for stem in ("structure", "execution_receipt"):
        field = stem + "_path"
        if not attempt.get(field):
            continue
        original = relative_artifact(attempt[field])
        draw_prefix = f"/{path.parent.name}/"
        if original.count(draw_prefix) != 1:
            raise ValueError(f"Artifact belongs to a different draw: {original}")
        local = path.parent / original.split(draw_prefix, 1)[1]
        checked(local, attempt[stem + "_sha256"])
        evidence["relocations"][field] = {"original": attempt[field], "local": str(local)}
        attempt[field] = str(local)
    if not attempt["valid"]:
        execution = path.parent / "run/execution.json"
        evidence["terminal_execution"] = ref(execution)
        if load(execution).get("exit_code") is None:
            if path not in supervised_failures:
                raise ValueError(f"Invalid record has no confirmed terminal execution: {path}")
            evidence["supervisor_failure"] = supervised_failures[path]
    return attempt, evidence


def build(output, attempt_paths, prior_plans, supervisor_reports=()):
    plan_ref = checked(PLAN, PLAN_SHA)
    plan = validate_plan(load(PLAN))
    frozen = {row["attempt_id"]: row for row in plan["native_calls"]}
    paired_plan = {row["design_id"]: row for row in plan["paired_rows"]}
    prior_refs = [ref(path) for path in prior_plans]
    if ORIGINAL_ARRAY_SHA not in {item["sha256"] for item in prior_refs}:
        raise ValueError("Original ten-case RF3 array is missing from the exclusion set")
    prepared_ids = set()
    for path in prior_plans:
        prior = load(path)
        if prior["fixed_subset_count"] != 45:
            raise ValueError("Prior array is not from the supplementary panel")
        ids = {row["design_id"] for row in prior["cases"]}
        if len(ids) != len(prior["cases"]) or ids & prepared_ids:
            raise ValueError("Repeated previously registered RF3 design")
        prepared_ids.update(ids)
    refolding_ids = {row["design_id"] for row in plan["refolding_rows"]}
    observed_ids = {row["design_id"] for row in plan["observed_controls"]}
    if prepared_ids - refolding_ids or not observed_ids <= prepared_ids:
        raise ValueError("Prior RF3 arrays must bind all five original observed controls")

    records = {}
    evidence = {}
    supervised_failures = {}
    for path in supervisor_reports:
        report = load(path)
        if report["scheduler_state"] != "FAILED":
            raise ValueError("Supervisor report does not confirm terminal failure")
        if "failed" in report:
            for row in report["failed"].values():
                if row["full_simulation_calls"] != 1:
                    continue
                attempted = Path(report["local_retrieval_prefix"]) / relative_artifact(row["attempt"])
                checked(attempted, row["attempt_sha256"])
                runtime = attempted.parent / "run/resolved_runtime.json"
                checked(runtime, row["runtime_sha256"])
                if (row["exit_code"] in (None, 0) or load(attempted)["valid"] is not False
                        or load(runtime)["full_simulation_calls"] != 1):
                    raise ValueError("Pool report does not confirm a sampled terminal failure")
                supervised_failures[attempted] = ref(path)
            continue
        for row in report["pristine_Eco8_attempts"].values():
            if row["valid"] is not False or row["exit_code"] in (None, 0):
                raise ValueError("Supervisor report does not confirm a failed draw")
            attempted = Path(row["attempt"])
            checked(attempted, row["attempt_sha256"])
            checked(attempted.parent / "run/execution.json",
                    report["artifacts"][str(attempted.parent / "run/execution.json")])
            supervised_failures[attempted] = ref(path)
    for path in attempt_paths:
        record, lineage = terminal_record(path, frozen, supervised_failures)
        identifier = record["attempt_id"]
        if identifier in records:
            raise ValueError(f"Duplicate terminal generation record: {identifier}")
        records[identifier], evidence[identifier] = record, lineage
    paired = index(plan, records)
    by_id = {row["design_id"]: row for row in paired["paired_rows"]}
    cases, payloads = [], {}
    for row in plan["refolding_rows"]:
        identifier = row["design_id"]
        entry = {**row, "status": "already_registered_for_prediction" if identifier in prepared_ids else "source_pending"}
        cases.append(entry)
        if identifier in prepared_ids:
            continue
        pair = by_id[identifier]
        parents = paired_plan[identifier].get("component_attempts", [identifier])
        entry["generation_evidence"] = {key: evidence[key] for key in parents if key in evidence}
        if not pair["valid"]:
            if any(key in records and not records[key]["valid"] for key in parents):
                entry["status"] = "source_failed"
            continue
        payload, failures = sequence_payload(pair)
        if failures:
            raise ValueError(f"Invalid available sequence pair: {identifier}")
        reference = reference_for(pair)
        if reference:
            structure_payload(Path(reference["structure"]["path"]), pair)
        name = "supplementary_refold_" + digest(identifier)[:20]
        inp = output / "inputs" / (name + ".json")
        payloads[inp] = payload
        entry.update(status="ready_for_native_CPU_preparation", reference=reference,
                     commands={"prepare": commands(WORKER, SETTINGS, SOURCE, BUNDLE, inp,
                                                   output / "native" / name, name, None)["prepare"]})
    output.mkdir(parents=True, exist_ok=False)
    (output / "inputs").mkdir()
    for inp, payload in payloads.items():
        write(inp, payload)
    for row in cases:
        if row["status"] == "ready_for_native_CPU_preparation":
            command = row["commands"]["prepare"]
            row["input"] = ref(Path(command[command.index("--input") + 1]))
    states = [{"attempt_id": key, "status": "pending" if key not in records else
               ("valid" if records[key]["valid"] else "failed"), "evidence": evidence.get(key)}
              for key in frozen]
    write(output / "paired_index.json", {"plan": plan_ref, "native_calls": states, **paired})
    ledger = output / "refold_ledger.json"
    write(ledger, {"generation_plan": plan_ref, "fragment_manifest": plan["manifest"],
                   "fixed_subset_count": 45, "CPU_preparation_count": len(payloads),
                   "worker": checked(WORKER, WORKER_SHA), "settings": checked(SETTINGS, SETTINGS_SHA),
                   "prior_arrays": prior_refs, "cases": cases})
    if payloads:
        write(output / "manifest.json", {"ledger": ref(ledger), "implementation": ref(
            SNAPSHOT / "scripts/prepare_joint_rf3_panel.py")})
    return dict(Counter(row["status"] for row in cases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, nargs="+", required=True)
    parser.add_argument("--prior-array", type=Path, action="append", required=True)
    parser.add_argument("--supervisor-report", type=Path, action="append", default=[])
    args = parser.parse_args()
    print(build(args.output, args.attempt, args.prior_array, args.supervisor_report))

#!/usr/bin/env python3
"""Merge immutable supplementary RF3 batches into the fixed 45-row panel.

A batch may provide a checksummed terminal_evidence JSON file with its
prediction_array_job_id, prediction_plan, and tasks. Each task entry records
the zero-based task, the Slurm array job_id (for example "123_0"), and the
terminal state from final per-task accounting. Omit still-unresolved tasks.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from run_rf3_fixed_panel_case import (
    SUPPLEMENTARY_LEDGER_SHA, case_identity, load, plan, sha, verify_ref,
)

OUTSIDE = "outside_current_prediction_batch"
TERMINAL = {
    "assessed", "prediction_missing", "prediction_failed_or_incomplete",
    "integrity_or_assessment_failure",
}
UNASSIGNED = {
    "source_pending", "source_failed", "source_unavailable",
    "ready_for_native_CPU_preparation",
}
TERMINAL_TASK_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED",
    "NODE_FAIL", "OUT_OF_MEMORY", "TIMEOUT",
}
OBSERVED = "observed_fragments"
GENERATED = "generated_or_derived"
REFOLD_SETTINGS = ("prediction_seed", "steps", "recycles", "samples", "MSA", "templates",
                   "coordinates_as_input")
PAIR_FIELDS = ("mode", "case_id", "evaluation_group", "source_partition")


def indexed_rows(rows):
    by_id = {row["design_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate fixed panel ID")
    return by_id


def compatible(rows, frozen):
    return rows.keys() == frozen.keys() and all(
        row["source_kind"] == frozen[identity]["source_kind"]
        for identity, row in rows.items()
    )


def compatible_ledger(rows, frozen):
    return compatible(rows, frozen) and all(
        all(type(row[key]) is type(frozen[identity][key]) and row[key] == frozen[identity][key]
            for key in REFOLD_SETTINGS)
        for identity, row in rows.items()
    )


def terminal_tasks(evidence_ref, job, plan_ref, case_count):
    if evidence_ref is None:
        return {}
    evidence = load(verify_ref(evidence_ref))
    if evidence["prediction_array_job_id"] != job or evidence["prediction_plan"] != plan_ref:
        raise ValueError("Scheduler evidence differs from the assigned prediction batch")
    tasks = {}
    for row in evidence["tasks"]:
        task = row["task"]
        if (type(task) is not int or not 0 <= task < case_count or task in tasks
                or row["job_id"] != f"{job}_{task}"):
            raise ValueError("Scheduler evidence has an invalid or duplicate array task")
        if row["state"] in TERMINAL_TASK_STATES:
            tasks[task] = row["state"]
        else:
            raise ValueError("Scheduler evidence contains a nonterminal task state")
    return tasks


def merge(config):
    original = config["original_ledger"]
    if original["sha256"] != SUPPLEMENTARY_LEDGER_SHA:
        raise ValueError("Expected the original supplementary cohort")
    original_ledger = load(verify_ref(original))
    frozen = indexed_rows(original_ledger["cases"])
    latest_ref = config["latest_ledger"]
    latest_ledger = load(verify_ref(latest_ref))
    latest = indexed_rows(latest_ledger["cases"])
    for field in ("generation_plan", "fragment_manifest", "settings"):
        if latest_ledger[field]["sha256"] != original_ledger[field]["sha256"]:
            raise ValueError("Latest ledger changed the frozen protocol")
        verify_ref(latest_ledger[field])
    if (Counter(row["source_kind"] for row in frozen.values()) != {OBSERVED: 5, GENERATED: 40}
            or not compatible_ledger(latest, frozen)):
        raise ValueError("Latest ledger changed the fixed cohort")

    generation = load(verify_ref(original_ledger["generation_plan"]))
    if not compatible_ledger(indexed_rows(generation["refolding_rows"]), frozen):
        raise ValueError("Frozen generation plan and original refolding cohort disagree")
    paired = indexed_rows(generation["paired_rows"])
    observed = indexed_rows(generation["observed_controls"])
    if paired.keys() & observed.keys() or observed.keys() != {
        identity for identity, row in frozen.items() if row["source_kind"] == OBSERVED
    }:
        raise ValueError("Observed control metadata differs from the fixed cohort")
    pair_metadata = {}
    for identity in frozen:
        metadata = observed[identity] if identity in observed else paired[identity]
        pair_metadata[identity] = {field: metadata[field] for field in PAIR_FIELDS}
        pair_metadata[identity]["condition"] = OBSERVED if identity in observed else metadata["condition"]

    assigned = {}
    jobs = set()
    plans = set()
    output_roots = set()
    for batch in config["batches"]:
        job = batch["prediction_array_job_id"]
        plan_ref = batch["prediction_plan"]
        if type(job) is not int or job <= 0 or job in jobs or plan_ref["sha256"] in plans:
            raise ValueError("Duplicate or invalid prediction batch")
        jobs.add(job)
        plans.add(plan_ref["sha256"])
        verified = plan(verify_ref(plan_ref), plan_ref["sha256"])
        cases = indexed_rows(verified["cases"])
        batch_manifest = load(verify_ref(verified["ledger"]))
        batch_ledger = indexed_rows(batch_manifest["cases"])
        settings = load(verify_ref(batch_manifest["settings"]))
        scheduler = terminal_tasks(batch.get("terminal_evidence"), job, plan_ref, len(cases))
        if not compatible_ledger(batch_ledger, frozen) or not cases or not cases.keys() <= frozen.keys():
            raise ValueError("Prediction plan changed the fixed cohort")
        if cases.keys() & assigned.keys():
            raise ValueError("A fixed panel row was assigned to multiple batches")

        assessment_ref = batch["assessment"]
        if assessment_ref is not None:
            report = load(verify_ref(assessment_ref))
            if (report["prediction_array_job_id"] != job or report["prediction_plan"] != plan_ref
                    or report["status"] != "finished_all_planned_accounted"
                    or (report["fixed_denominator"], report["fixed_observed_denominator"],
                        report["fixed_generated_denominator"]) != (45, 5, 40)
                    or report["prediction_batch_denominator"] != len(cases)):
                raise ValueError("Assessment does not match its assigned prediction batch")
            results = indexed_rows(report["cases"])
            if not compatible(results, frozen) or any(
                result["status"] not in (TERMINAL if identity in cases else {OUTSIDE})
                for identity, result in results.items()
            ):
                raise ValueError("Assessment row scope differs from its assigned prediction batch")
        else:
            results = {}

        for task, (identity, case) in enumerate(cases.items()):
            row = case["ledger_row"]
            output_root, prepared = case_identity(case)
            output_root = output_root.resolve()
            if output_root in output_roots:
                raise ValueError("Multiple panel rows claim the same prediction directory")
            output_roots.add(output_root)
            if not compatible_ledger({identity: row}, {identity: frozen[identity]}):
                raise ValueError("Prediction changed frozen refolding fields")
            result = results.get(identity, {"status": "assessment_pending"})
            scope = (
                "observed_binary_fragment_accuracy_previously_exposed" if row["source_kind"] == OBSERVED
                else "generated_scaffold_self_consistency" if row["reference"] is not None
                else "prediction_geometry_only"
            )
            if results and result["reference_scope"] != scope:
                raise ValueError("Assessment used a stale reference scope")
            if result["status"] == "assessed":
                from assess_supplementary_rf3_panel import verify_prediction

                prediction, execution_sha = verify_prediction(
                    case, task, str(job), plan_ref["sha256"], settings, output_root, prepared
                )
                if (result["execution_sha256"] != execution_sha
                        or result["prediction_sha256"] != sha(prediction)):
                    raise ValueError("Assessment prediction or execution digest differs from the actual artifact")
                comparison = result.get("comparison")
                if ((scope == "prediction_geometry_only") != (comparison is None)
                        or (row["source_kind"] == GENERATED and comparison is not None
                            and comparison["primary_accuracy_eligible"])):
                    raise ValueError("Assessment changed applicability of structural metrics")
                reference = result["reference"]
                expected_reference = {"scope": scope}
                if row["source_kind"] == OBSERVED:
                    expected_reference.update({
                        key: row["provenance"][key] for key in ("observed_atoms", "binary_reference")
                    })
                elif row["reference"] is not None:
                    expected_reference["structure"] = row["reference"]["structure"]
                if reference != expected_reference:
                    raise ValueError("Assessment changed the bound reference artifact")
            if task in scheduler:
                result = {**result, "scheduler_terminal_state": scheduler[task]}
            elif result["status"] in TERMINAL - {"assessed"}:
                result = {**result, "assessment_status": result["status"],
                          "status": "prediction_terminal_evidence_pending"}
            assigned[identity] = {**result, "prediction_array_job_id": job,
                                  "prediction_plan": plan_ref, "assessment": assessment_ref}

    rows = []
    for identity, row in latest.items():
        source_status = row["status"]
        if identity in assigned:
            if source_status not in {"already_registered_for_prediction", "ready_for_native_CPU_preparation"}:
                raise ValueError("Assigned row conflicts with latest source status")
            result = assigned[identity]
        else:
            if source_status not in UNASSIGNED:
                raise ValueError("Missing prediction batch for registered row")
            result = {"status": source_status}
        rows.append({**result, **pair_metadata[identity], "design_id": identity, "source_kind": row["source_kind"],
                     "source_status": source_status})
    unfinished = (UNASSIGNED - {"source_failed", "source_unavailable"}) | {"assessment_pending", "prediction_terminal_evidence_pending"}
    counts = {
        source: dict(Counter(row["status"] for row in rows if row["source_kind"] == source))
        for source in (OBSERVED, GENERATED)
    }
    condition_mode_counts = {}
    for row in rows:
        if row["source_kind"] == GENERATED:
            condition = condition_mode_counts.setdefault(row["condition"], {})
            condition.setdefault(row["mode"], Counter())[row["status"]] += 1
    return {
        "status": "partial_snapshot" if any(row["status"] in unfinished for row in rows)
        else "all_fixed_rows_accounted",
        "fixed_denominator": 45, "fixed_observed_denominator": 5,
        "fixed_generated_denominator": 40, "counts_by_source_kind": counts,
        "generated_counts_by_condition_and_mode": condition_mode_counts,
        "original_ledger": original, "latest_ledger": latest_ref,
        "batches": config["batches"], "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load(verify_ref({"path": str(args.config), "sha256": args.config_sha256}))
    result = merge(config)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True)
        stream.write("\n")

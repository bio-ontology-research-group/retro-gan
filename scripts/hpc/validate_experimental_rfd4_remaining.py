#!/usr/bin/env python3
"""Check remaining RFD4 bindings and native imports without sampling or a GPU."""

import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys


MODELS = ("pristine_RFD4", "supplementary_adapted_RFD4")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def batch_membership(proposal, plan):
    rows = {row["attempt_id"]: row for row in plan["native_calls"]}
    retained = set(proposal["completed_RFD4"])
    if retained != {row["attempt_id"] for row in rows.values()
                    if row["generator"] == MODELS[0] and row["case_id"] == "Ec83_development"
                    and row["mode"] == "joint"}:
        raise ValueError("Retained RFD4 identities differ from the two completed draws")
    rfd3 = {row["attempt_id"] for row in rows.values() if row["generator"] not in MODELS}
    if rfd3 != set(proposal["completed_RFD3"]["attempt_ids"]) or len(rfd3) != 10:
        raise ValueError("Retained RFD3 identities differ from the ten planned draws")
    for field in ("selection_binding", "training_prepared"):
        if proposal["adapted_gate"][field] is not None:
            raise ValueError("Adapted binding is deferred until final selection")
    pilots = set()
    scheduled = []
    for batch in proposal["batches"]:
        identifiers = batch["attempt_ids"]
        model, mode = batch["model"], batch["mode"]
        members = [rows[ident] for ident in identifiers]
        if (len(identifiers) != 2 or len({row["input_task_id"] for row in members}) != 1
                or any(row["generator"] != model or row["mode"] != mode for row in members)):
            raise ValueError("A resource pair must share model, mode and exact input size")
        if batch["role"] == "resource_pilot":
            if (model, mode) in pilots:
                raise ValueError("Multiple resource pilots for one model/mode")
            pilots.add((model, mode))
        elif batch["role"] != "remaining":
            raise ValueError("Unexpected resource batch role")
        scheduled.extend(identifiers)
    expected = rows.keys() - retained - rfd3
    if (Counter(scheduled) != Counter(expected)
            or len({batch["id"] for batch in proposal["batches"]}) != len(proposal["batches"])
            or pilots != {(rows[ident]["generator"], rows[ident]["mode"]) for ident in expected}):
        raise ValueError("Remaining batches changed the frozen denominator")
    return rows, scheduled


def cpu_check(proposal, snapshot):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("CPU validation requires CUDA hidden")
    sys.path.insert(0, str(snapshot / "scripts"))
    from run_experimental_generation import checked, expected, read, validate_plan
    from retro_gan.models.joint_diffusion import file_sha
    from retro_gan.models.joint_rfd4 import verify_release
    from rfproteina.generate import run_generation

    plan = validate_plan(read(checked(proposal["generation_plan"])))
    rows, scheduled = batch_membership(proposal, plan)
    checked(proposal["environment_lock"])
    probe = read(checked(proposal["worker_probe"]))
    if (probe["status"] != "cpu_preflight_passed_pending_separate_gpu_authorization"
            or probe["allocated_GPU_count"] != 0 or probe["real_two_worker_tensor_transfer_passed"] is not True):
        raise ValueError("Previously verified two-worker short-TMPDIR probe required")
    backend = proposal["activation_fields"]["backends"]["rfd4"]
    for artifact in backend["pinned_files"]:
        checked(artifact)
    source = Path(backend["source"]).resolve()
    if not Path(inspect.getfile(inspect.unwrap(run_generation))).resolve().is_relative_to(source):
        raise ValueError("Native generation import is outside the pinned release")
    release = verify_release(source, Path(backend["bundle"]))
    for ident, history in proposal["completed_RFD4"].items():
        checked(history["evidence"])
        attempt = read(checked(history["attempt"]))
        checked(history["structure"])
        if (attempt["attempt_id"] != ident or not attempt["valid"]
                or attempt["structure_sha256"] != history["structure"]["sha256"]):
            raise ValueError("Retained successful RFD4 output is inconsistent")
    for failure in proposal["historical_RFD4_failures"]:
        checked(failure["evidence"])
        attempt = read(checked(failure["attempt"]))
        if attempt["attempt_id"] != failure["attempt_id"] or attempt["valid"]:
            raise ValueError("A retained failure differs from its original attempt")
    for artifact in proposal["completed_RFD3"]["evidence"]:
        checked(artifact)
    for ident in scheduled:
        if any((Path(root) / digest(ident)).exists() for root in
               [*proposal["prior_output_roots"], proposal["output_root"]]):
            raise FileExistsError(f"Remaining call already has an attempt directory: {ident}")
    tasks = {rows[ident]["input_task_id"]: expected(rows[ident]) for ident in scheduled}
    if tasks.keys() != proposal["prepared_inputs"].keys() or len(tasks) != 12:
        raise ValueError("RFD4 prepared input denominator changed")
    for name, polymers in tasks.items():
        binding = proposal["prepared_inputs"][name]
        receipt = read(checked(binding["receipt"]))
        audits = receipt["invariance_audit"]["encoder_invariance"]
        if (receipt["status"] != "passed" or receipt["cpu_only"] is not True
                or receipt["expected_polymers"] != polymers or receipt["release"] != release
                or receipt["input_sha256"] != file_sha(Path(binding["prepared"]) / "input.cif")
                or set(audits) != {"conditioning", "sequence_representation", "pair_representation"}
                or any(a["exactly_equal"] is not True or a["max_absolute_difference"] != 0
                       for a in audits.values())):
            raise ValueError(f"Changed free-input CPU receipt: {name}")
    return {"status": "CPU_validation_passed_no_sampling", "native_calls": 70,
            "completed_calls": 12, "remaining_calls": len(scheduled),
            "retained_failed_dispatches": len(proposal["historical_RFD4_failures"]),
            "RFD4_prepared_inputs": len(tasks), "reused_two_worker_probe_job": probe["job_id"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proposal", type=Path, required=True)
    parser.add_argument("--proposal-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if hashlib.sha256(args.proposal.read_bytes()).hexdigest() != args.proposal_sha256:
        raise ValueError("Proposed dispatch changed")
    proposal = json.loads(args.proposal.read_text())
    snapshot_manifest = proposal["native_snapshot"]
    if hashlib.sha256(Path(snapshot_manifest["path"]).read_bytes()).hexdigest() != snapshot_manifest["sha256"]:
        raise ValueError("Native snapshot manifest changed")
    snapshot = Path(snapshot_manifest["path"]).resolve().parent
    if os.environ.get("PYTHONPATH") != str(snapshot / "src"):
        raise ValueError("Require snapshot-only imports")
    import subprocess
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=snapshot, check=True)
    result = cpu_check(proposal, snapshot)
    with args.output.open("x") as handle:
        json.dump(dict(result, proposal_sha256=args.proposal_sha256), handle, indent=2)
        handle.write("\n")

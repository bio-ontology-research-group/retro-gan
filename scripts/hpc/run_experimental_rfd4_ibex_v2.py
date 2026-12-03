#!/usr/bin/env python3
"""Dispatch reviewed frozen supplementary RFD4 calls using the cached IBEX release."""

import argparse
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(ref):
    path = Path(ref["path"])
    if path.is_symlink() or sha(path) != ref["sha256"]:
        raise ValueError(f"Changed artifact: {path}")
    return path


def read(path):
    return json.loads(Path(path).read_text())


def validate_capacity(plan, evidence_path):
    evidence = read(evidence_path)
    allocations = {}
    for line in checked(evidence["scheduler_accounting"]).read_text().splitlines():
        job, partition, state, node = line.split("|")
        if state != "COMPLETED" or not partition.startswith("gpu") or job in allocations:
            raise ValueError("The source GPU measurements require completed Slurm allocations")
        allocations[job] = node
    members = evidence["nodes"]
    if (not members or plan["eligible_nodes"] != sorted(members)
            or plan["exclude_other_a100_nodes"] != evidence["excluded_a100_nodes"]
            or set(members) & set(evidence["excluded_a100_nodes"])):
        raise ValueError("The dispatch node allowlist differs from the measured evidence")
    for node, item in members.items():
        if allocations.get(item["completed_job"]) != node:
            raise ValueError(f"GPU evidence is assigned to the wrong node: {node}")
        with checked(item["telemetry"]).open() as file:
            rows = list(csv.DictReader(file, skipinitialspace=True))
        if not rows or any(row.get("name") != "NVIDIA A100-SXM4-80GB"
                           or row.get("memory.total [MiB]") != "81920 MiB" for row in rows):
            raise ValueError(f"No measured A100 80 GB device on {node}")


def validate(plan):
    refs = {key: checked(ref) for key, ref in plan["refs"].items()}
    snapshot = refs["snapshot"].resolve().parent
    if os.environ.get("PYTHONPATH") != str(snapshot / "src"):
        raise ValueError("Use the immutable native source snapshot")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=snapshot, check=True)
    sys.path.insert(0, str(snapshot / "scripts"))
    from experimental_rfd4_selection import verify_selected_adapter
    from run_experimental_generation import expected, validate_plan
    from rfproteina.generate import run_generation

    source = Path("outputs/tools/rfd4-db115afc").resolve()
    if not Path(inspect.getfile(inspect.unwrap(run_generation))).resolve().is_relative_to(source):
        raise ValueError("IBEX native generator import differs from the released source")

    frozen = validate_plan(read(refs["frozen"]))
    calls = {row["attempt_id"]: row for row in frozen["native_calls"]}
    old = read(refs["ORIX_result"])
    history = read(refs["inventory"])
    recovery = {row["attempt_id"] for row in history if row["recovery_proposed"]}
    if (len(history) != 52 or len({row["attempt_id"] for row in history}) != 52
            or {row["attempt_id"] for row in history} != old["outputs"].keys() | old["failed"].keys() | set(old["not_started"])
            or len(recovery) != 4 or any(old["failed"][ident]["full_simulation_calls"] is not None for ident in recovery)):
        raise ValueError("IBEX inventory must preserve all ORIX outcomes")
    for item in history:
        if not item["recovery_proposed"]:
            continue
        ident, archived = item["attempt_id"], item["archived"]
        attempt = read(checked(archived["attempt"]))
        if (attempt["valid"] or attempt["attempt_id"] != ident
                or archived["attempt"]["sha256"] != old["failed"][ident]["attempt_sha256"]):
            raise ValueError("Prior failed attempt does not match recovery proof")
        if "execution" in archived:
            command = read(checked(archived["execution"]))["command"]
            runtime = command[command.index("--runtime-output") + 1]
            old_root = str(Path(old["failed"][ident]["attempt"]).parent)
            if not runtime.endswith(f"/{old_root}/run/resolved_runtime.json"):
                raise ValueError("Prior native runtime path differs from recovery proof")
    task_ids = [row["attempt_id"] for row in plan["tasks"]]
    if len(task_ids) != 44 or set(task_ids) != set(old["not_started"]) | recovery:
        raise ValueError("IBEX scope is forty never-started and four proved pre-simulation attempts")
    validate_capacity(plan, refs["node_capacity"])
    prior_pilot = read(refs["existing_pilot"])
    if (plan["proposed_pilot_indices"] != [4, 9]
            or prior_pilot["approved_task_indices"] != [0, 1]
            or prior_pilot["tasks"] != plan["tasks"]
            or not set(plan["approved_task_indices"]) <= {4, 9}
            or any(task_ids[index] not in old["not_started"] for index in [4, 9])):
        raise ValueError("Expanded pilot must use the separate never-started seed-23 calls")
    selection = read(refs["source_selection"])
    portable = read(refs["portable_selection"])
    original_root = "/mnt/data/u/hohndor/retro-gan/"
    fields = ("selected_training_receipt", "selected_adapter")
    expected_selection = dict(selection)
    for field in fields:
        if not selection[field].startswith(original_root):
            raise ValueError("Expected original ORIX selection paths")
        expected_selection[field] = selection[field][len(original_root):]
    if portable != expected_selection:
        raise ValueError("Adapter relocation changed scientific or approval evidence")
    bindings = {}
    for label in ("pristine", "adapted", "recovery"):
        activation = read(refs[label])
        members = [row["attempt_id"] for row in plan["tasks"] if row["activation"] == label]
        generator = "supplementary_adapted_RFD4" if label == "adapted" else "pristine_RFD4"
        root = ("outputs/experimental-generation-rfd4-ibex-recovery-v1" if label == "recovery"
                else "outputs/experimental-generation-rfd4-remaining-v1")
        if (activation["approved_attempt_ids"] != members or activation["approved_models"] != [generator]
                or any((ident in recovery) != (label == "recovery") for ident in members)
                or activation["output_root"] != root or activation["generation_plan_sha256"] != plan["refs"]["frozen"]["sha256"]
                or activation["backends"]["rfd4"]["minimum_GPU_bytes"] != 75_000_000_000
                or any(calls[ident]["generator"] != generator for ident in members)):
            raise ValueError("Activation changes frozen model/scope or IBEX resource boundary")
        if label == "adapted":
            if activation["selection_binding"] != plan["refs"]["portable_selection"]:
                raise ValueError("Adapted activation must use the verified portable selection")
        elif activation.get("selection_binding") is not None:
            raise ValueError("Pristine attempts cannot load an adapter")
        bindings.update(activation["prepared_inputs"])
    if len(bindings) != 12:
        raise ValueError("Expected all twelve existing RFD4 CPU inputs")
    for name, binding in bindings.items():
        receipt = read(checked(binding["receipt"]))
        row = next(row for row in calls.values() if row["input_task_id"] == name)
        audit = receipt["invariance_audit"]["encoder_invariance"]
        if (receipt["status"] != "passed" or receipt["expected_polymers"] != expected(row)
                or sha(Path(binding["prepared"]) / "input.cif") != receipt["input_sha256"]
                or receipt["release"] != selection["release"]
                or set(audit) != {"conditioning", "sequence_representation", "pair_representation"}
                or any(v["exactly_equal"] is not True or v["max_absolute_difference"] != 0 for v in audit.values())):
            raise ValueError(f"Changed CPU preparation: {name}")
    adapted = read(refs["adapted"])
    verified = verify_selected_adapter(refs["portable_selection"], Path(adapted["training_prepared"]), selection["release"])
    return refs, snapshot, verified


def run(plan, refs, snapshot, index):
    if not 0 <= index < len(plan["tasks"]):
        raise ValueError("Outside reviewed Slurm mapping")
    task = plan["tasks"][index]
    activation_path = refs[task["activation"]]
    activation = read(activation_path)
    if (plan["status"] != "parent_approved_IBEX_RFD4_fallback"
            or index not in plan["approved_task_indices"]
            or activation["status"] != "parent_approved_supplementary_generation"
            or os.environ["SLURMD_NODENAME"] not in plan["eligible_nodes"]):
        raise ValueError("Task or host outside approved IBEX fallback")
    import torch
    import uuid
    if torch.cuda.device_count() != 1:
        raise ValueError("Require exactly one allocated GPU")
    props = torch.cuda.get_device_properties(0)
    if "A100" not in props.name or props.total_memory < 75_000_000_000 or not torch.cuda.is_bf16_supported():
        raise ValueError("Require measured A100 80 GB capacity with BF16")
    gpu = "GPU-" + str(uuid.UUID(str(props.uuid).removeprefix("GPU-")))
    resource = Path("outputs/experimental-rfd4-ibex-resources") / os.environ["SLURM_JOB_ID"]
    resource.mkdir(parents=True, exist_ok=False)
    ident = task["attempt_id"]
    attempt_dir = Path(activation["output_root"]) / hashlib.sha256(ident.encode()).hexdigest()[:20]
    if attempt_dir.exists():
        raise FileExistsError("Existing draw must be retained")
    argv = [sys.executable, str(snapshot / "scripts/run_experimental_generation.py"),
            "--plan", str(refs["frozen"]), "--activation", str(activation_path), "--attempt-id", ident]
    with (resource / "gpu-utilization.csv").open("x") as log:
        monitor = subprocess.Popen(["nvidia-smi", f"--id={gpu}", "--format=csv", "-l", "2",
            "--query-gpu=timestamp,uuid,utilization.gpu,memory.used"], stdout=log)
        try:
            result = subprocess.run(argv)
        finally:
            monitor.terminate()
            monitor.wait()
    receipt = attempt_dir / "attempt.json"
    if result.returncode or not receipt.is_file() or read(receipt).get("valid") is not True:
        raise SystemExit("Original attempt failed; preserve without retry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--task", type=int)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    plan = read(checked({"path": args.plan, "sha256": args.plan_sha256}))
    refs, snapshot, selected = validate(plan)
    if args.validate_only:
        print(json.dumps({"status": "CPU_bindings_verified_no_sampling", "calls": len(plan["tasks"]),
                          "adapter_state_sha256": selected["adapter_state_sha256"],
                          "selection_sha256": selected["selection_sha256"]}))
    else:
        if args.task is None:
            parser.error("--task required for native execution")
        run(plan, refs, snapshot, args.task)

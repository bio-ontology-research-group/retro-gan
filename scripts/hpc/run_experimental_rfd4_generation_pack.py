#!/usr/bin/env python3
"""Run one reviewed short pack of existing frozen supplementary RFD4 calls."""

import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_experimental_rfd4_continuation import checked
from run_experimental_rfd4_packed import affinity, environment, gpu_rows, short_tmp, terminate, utilization_low


def read(path):
    return json.loads(path.read_text())


def attempt_path(root, attempt):
    return root / hashlib.sha256(attempt.encode()).hexdigest()[:20]


def bindings(plan):
    refs = plan["refs"]
    resolved = {key: checked(ref) for key, ref in refs.items()}
    for key, module in (("supervisor", __name__), ("packed_helpers", "run_experimental_rfd4_packed"),
                        ("continuation_helpers", "run_experimental_rfd4_continuation")):
        if resolved[key].resolve() != Path(sys.modules[module].__file__).resolve():
            raise ValueError(f"Unexpected packed generation implementation: {key}")
    frozen, inventory, cpu, activation, packing = (read(resolved[key]) for key in
        ("generation_plan", "remaining_inventory", "cpu_validation", "generation_activation", "packing"))
    if (cpu["status"] != "CPU_validation_passed_no_sampling"
            or cpu["proposal_sha256"] != refs["remaining_inventory"]["sha256"]
            or inventory["generation_plan"] != refs["generation_plan"]
            or packing["remaining_inventory"] != refs["remaining_inventory"]):
        raise ValueError("CPU validation does not bind this frozen generation inventory")
    original = [identifier for wave in inventory["batches"] for identifier in wave["attempt_ids"]]
    excluded = {row["attempt_id"]: row for row in packing["terminal_failed_attempts"]}
    scheduled = [identifier for wave in packing["packs"] for identifier in wave["attempt_ids"]]
    if (len(original) != 58 or len(set(original)) != 58 or len(excluded) != 2
            or packing["failed_activation"] != refs["failed_activation"]
            or set(excluded) != set(read(resolved["failed_activation"])["approved_attempt_ids"])
            or len(scheduled) != len(set(scheduled)) or set(original) != set(scheduled) | excluded.keys()
            or set(scheduled) & excluded.keys()):
        raise ValueError("Packing changed membership or repeated a terminal failed call")
    for identifier, row in excluded.items():
        attempt = read(checked(row["attempt"]))
        runtime = read(checked(row["runtime"]))
        if attempt["attempt_id"] != identifier or attempt["valid"] or runtime["full_simulation_calls"] != 1:
            raise ValueError("Terminal RFD4 failure evidence does not match the original call")
    pack, = [item for item in packing["packs"] if item["id"] == plan["pack_id"]]
    selected = pack["attempt_ids"]
    rows = {row["attempt_id"]: row for row in frozen["native_calls"]}
    root = Path(inventory["output_root"])
    expected_inputs = {rows[identifier]["input_task_id"] for identifier in selected}
    modes = sorted(rows[identifier]["mode"] for identifier in selected)
    if (modes not in (["joint", "joint"], ["protein_only", "protein_only", "rna_only", "rna_only"])
            or any(rows[identifier]["generator"] != pack["model"] for identifier in selected)
            or (pack["model"] == "supplementary_adapted_RFD4") != bool(activation.get("selection_binding"))
            or activation["prepared_inputs"] != {key: inventory["prepared_inputs"][key] for key in expected_inputs}
            or activation["approved_attempt_ids"] != selected or activation["approved_models"] != [pack["model"]]
            or Path(activation["output_root"]) != root
            or any(activation[key] != value for key, value in inventory["activation_fields"].items())):
        raise ValueError("Pack differs from the CPU-validated selection")
    if any(attempt_path(path, identifier).exists() for identifier in selected
           for path in [root, *(Path(name) for name in inventory["prior_output_roots"])]):
        raise FileExistsError("At least one fixed call has already been attempted")
    if pack["role"] == "remaining":
        qualification = read(resolved["utilization_qualification"])
        if (qualification["status"] != "parent_approved_generation_pack_utilization"
                or qualification["model"] != pack["model"] or qualification["modes"] != modes
                or qualification["device"] != "NVIDIA H200"
                or qualification["sustained_utilization_pct"] < 75):
            raise ValueError("Continuation requires reviewed utilization for the same packing")
    elif pack["role"] != "resource_pilot":
        raise ValueError("Unknown resource role")
    return resolved, root, selected, activation


class UtilizationGuard:
    """Bound cold startup separately from measured native GPU work."""

    def __init__(self, started):
        self.startup_deadline = started + 120
        self.startup_samples = []
        self.active_samples = []

    def observe(self, sample, native_sampling):
        if not self.active_samples and (not native_sampling or sample < 75):
            self.startup_samples.append(sample)
            return "startup"
        if native_sampling:
            self.active_samples.append(sample)
            return "active"
        return "outside_native_sampling"

    def stop_reason(self, now, native_sampling):
        if not self.active_samples and now >= self.startup_deadline:
            return "startup_without_qualified_GPU_sample"
        if native_sampling and utilization_low(self.active_samples):
            return "persistent_low_utilization"
        return None


def phase(path):
    try:
        runtime = read(path / "run/resolved_runtime.json")
    except (OSError, ValueError):
        return "startup"
    if "cuda_peak_allocated_bytes" in runtime:
        return "finished"
    return "sampling" if runtime.get("full_simulation_calls") == 1 else "startup"


def run(refs, root, selected, activation):
    started = time.monotonic()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 16 or os.environ.get("SLURM_CPUS_PER_TASK") != "16":
        raise ValueError("Expected sixteen Slurm-bound CPU slots")
    job = os.environ["SLURM_JOB_ID"]
    work = Path("work/experimental-fragments/packed-generation").resolve() / job
    work.mkdir(parents=True)
    temporary = Path("/mnt/data/u/hohndor/rg-t") / job
    temporary.mkdir(mode=0o700)
    driver = work / "cuda-driver"
    snapshot = Path(activation["backends"]["rfd4"]["source_snapshot"]).resolve()
    environments = [environment(str(i), 1, snapshot, work, driver,
                                short_tmp(temporary / str(i))) for i in range(len(selected))]
    os.sched_setaffinity(0, cpus[14:])
    with (work / "driver-preflight.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(refs["driver_preflight"]), "--directory", str(driver),
                        "--output", str(work / "device.json")], env=environments[0], stdout=log,
                       stderr=subprocess.STDOUT, timeout=90, check=True)
    uuid = read(work / "device.json")["GPU_UUID"]
    root.mkdir(parents=True, exist_ok=True)
    paths = {identifier: attempt_path(root, identifier) for identifier in selected}
    processes = []
    children = {}
    reason = "supervisor_error"
    seen = 0
    telemetry = work / "gpu-utilization.csv"
    guard = UtilizationGuard(time.monotonic())
    try:
        with telemetry.open("x") as log:
            processes.append(subprocess.Popen(["nvidia-smi", f"--id={uuid}", "--format=csv", "-l", "2",
                "--query-gpu=timestamp,uuid,utilization.gpu,memory.used"], stdout=log, start_new_session=True))
        monitor = processes[0]
        for index, (identifier, env) in enumerate(zip(selected, environments, strict=True)):
            slots = cpus[index * 14 // len(selected):(index + 1) * 14 // len(selected)]
            command = [sys.executable, "-B", str(snapshot / "scripts/run_experimental_generation.py"),
                       "--plan", str(refs["generation_plan"]), "--activation", str(refs["generation_activation"]),
                       "--attempt-id", identifier]
            with (work / f"child-{index}.log").open("x") as log:
                child = subprocess.Popen(affinity(slots) + command, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            children[identifier] = child
            processes.append(child)
        last_telemetry = time.monotonic()
        with (work / "phase-samples.jsonl").open("x") as phase_log:
            while any(child.poll() is None for child in children.values()):
                now = time.monotonic()
                states = {identifier: phase(path) for identifier, path in paths.items()}
                native_sampling = "sampling" in states.values()
                observed = list(gpu_rows(telemetry, uuid))
                if len(observed) > seen:
                    last_telemetry = now
                for timestamp, sample in observed[seen:]:
                    interval = guard.observe(sample, native_sampling)
                    event = {"timestamp": timestamp, "utilization_pct": sample,
                             "generation": states, "utilization_interval": interval}
                    print(json.dumps(event), file=phase_log, flush=True)
                seen = len(observed)
                if monitor.poll() is not None or now - last_telemetry > 10:
                    reason = "telemetry_failed"
                    break
                if now - started >= 550:
                    reason = "bounded_wall_budget"
                    break
                stop_reason = guard.stop_reason(now, native_sampling)
                if stop_reason:
                    reason = stop_reason
                    break
                time.sleep(0.25)
            else:
                reason = "finished"
    finally:
        terminate(processes)
        attempts = {}
        for identifier, directory in paths.items():
            path = directory / "attempt.json"
            attempts[identifier] = {"valid": path.is_file() and read(path).get("valid") is True,
                                    "receipt_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
                                    if path.is_file() else None,
                                    "exit_code": children[identifier].returncode if identifier in children else None}
        report = {"status": reason, "gpu_uuid": uuid, "attempts": attempts,
                  "startup_samples_pct": guard.startup_samples, "active_samples_pct": guard.active_samples,
                  "finished_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
        (work / "packed-generation-result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if reason == "finished" and all(row["valid"] and row["exit_code"] == 0
                                           for row in attempts.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    plan = read(checked({"path": str(args.plan), "sha256": args.plan_sha256}))
    inputs = bindings(plan)
    if args.validate_only:
        print(json.dumps({"status": "bindings_verified_no_sampling", "attempt_ids": inputs[2]}))
    else:
        if (plan["status"] != "parent_approved_supplementary_RFD4_pack"
                or inputs[3]["status"] != "parent_approved_supplementary_generation"):
            raise ValueError("Exact parent GPU activation required")
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
        raise SystemExit(run(*inputs))

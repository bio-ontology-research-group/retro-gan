#!/usr/bin/env python3
"""Fill a bounded ORIX pool with original supplementary RFD4 generation calls."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from run_experimental_rfd4_continuation import checked
from run_experimental_rfd4_generation_pack import UtilizationGuard, attempt_path, phase, read
from run_experimental_rfd4_packed import SHORT_TMP_ROOT, affinity, environment, gpu_rows, short_tmp, terminate


def verify(plan):
    refs = plan["refs"]
    paths = {key: checked(ref) for key, ref in refs.items()}
    for key, module in (("supervisor", __name__), ("packed_helpers", "run_experimental_rfd4_packed"),
                        ("continuation_helpers", "run_experimental_rfd4_continuation"),
                        ("guard", "run_experimental_rfd4_generation_pack")):
        if paths[key].resolve() != Path(sys.modules[module].__file__).resolve():
            raise ValueError(f"Loaded implementation changed: {key}")
    inventory = read(paths["inventory"])
    frozen = read(paths["generation_plan"])
    original = {ident for pack in inventory["batches"] for ident in pack["attempt_ids"]}
    failed = read(paths["failures"])["terminal_failed_attempts"]
    completed = read(paths["completed"])["outputs"]
    superseded = {row["attempt_id"] for row in failed} | completed.keys()
    queue = plan["attempt_ids"]
    if (inventory["generation_plan"] != refs["generation_plan"]
            or read(paths["cpu_validation"])["proposal_sha256"] != refs["inventory"]["sha256"]
            or len(original) != 58 or len(superseded) != 6 or len(queue) != 52
            or len(set(queue)) != 52 or set(queue) != original - superseded
            or plan["workers"] != 6 or plan["cpus"] != 16
            or read(paths["cpu_validation"])["status"] != "CPU_validation_passed_no_sampling"):
        raise ValueError("Resource pool differs from the frozen 52 unresolved calls")
    root = Path(inventory["output_root"])
    for row in failed:
        attempt = read(checked(row["attempt"]))
        if attempt["valid"] or attempt["attempt_id"] != row["attempt_id"]:
            raise ValueError("Terminal failure identity changed")
    for ident, row in completed.items():
        attempt = read(checked({"path": row["attempt"], "sha256": row["attempt_sha256"]}))
        if not attempt["valid"] or attempt["attempt_id"] != ident:
            raise ValueError("Completed attempt identity changed")
    rows = {row["attempt_id"]: row for row in frozen["native_calls"]}
    activation_paths = {}
    for model, key in (("pristine_RFD4", "pristine_activation"),
                       ("supplementary_adapted_RFD4", "adapted_activation")):
        activation = read(paths[key])
        expected = [ident for ident in queue if rows[ident]["generator"] == model]
        inputs = {rows[ident]["input_task_id"] for ident in expected}
        if (activation["approved_attempt_ids"] != expected or activation["approved_models"] != [model]
                or Path(activation["output_root"]) != root
                or activation["prepared_inputs"] != {task: inventory["prepared_inputs"][task] for task in inputs}
                or any(activation[k] != val for k, val in inventory["activation_fields"].items())):
            raise ValueError("Activation changes exact frozen pool membership or settings")
        if model == "supplementary_adapted_RFD4":
            if checked(activation["selection_binding"]).resolve() != paths["selection"].resolve():
                raise ValueError("Pool adapter differs from final selection")
        elif activation.get("selection_binding"):
            raise ValueError("Pristine activation cannot load an adapter")
        activation_paths.update(dict.fromkeys(expected, paths[key]))
    if set(queue) != activation_paths.keys() or any(
            attempt_path(path, ident).exists() for ident in queue
            for path in (root, *(Path(name) for name in inventory["prior_output_roots"]))):
        raise FileExistsError("The pool contains an off-plan or previously attempted call")
    return paths, root, activation_paths


def run(plan, paths, root, activation_paths):
    start = time.monotonic()
    started_unix = time.time()
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != plan["cpus"]:
        raise ValueError("Expected sixteen Slurm-bound CPU slots")
    job = os.environ["SLURM_JOB_ID"]
    work = Path("work/experimental-fragments/generation-pool").resolve() / job
    work.mkdir(parents=True, exist_ok=False)
    temporary = SHORT_TMP_ROOT / job
    temporary.mkdir(mode=0o700)
    driver = work / "cuda-driver"
    snapshot = Path(read(paths["pristine_activation"])["backends"]["rfd4"]["source_snapshot"]).resolve()
    env = environment("driver", 1, snapshot, work, driver, short_tmp(temporary / "d"))
    os.sched_setaffinity(0, cpus[12:])
    with (work / "driver-preflight.log").open("x") as log:
        subprocess.run([sys.executable, "-B", str(paths["driver_preflight"]), "--directory", str(driver),
                        "--output", str(work / "device.json")], env=env, stdout=log,
                       stderr=subprocess.STDOUT, timeout=90, check=True)
    uuid = read(work / "device.json")["GPU_UUID"]
    runner = snapshot / "scripts/run_experimental_generation.py"
    pending = iter(enumerate(plan["attempt_ids"]))
    slots = {index: None for index in range(plan["workers"])}
    results = {}
    telemetry = work / "gpu-utilization.csv"
    processes = []
    guard = UtilizationGuard(time.monotonic())
    reason = "supervisor_error"
    end_of_queue = False
    child_failed = False
    seen = 0
    last_sampling = None
    last_telemetry = time.monotonic()
    try:
        with telemetry.open("x") as log:
            monitor = subprocess.Popen(["nvidia-smi", f"--id={uuid}", "--format=csv", "-l", "2",
                "--query-gpu=timestamp,uuid,utilization.gpu,memory.used"], stdout=log, start_new_session=True)
        processes.append(monitor)
        with (work / "phase-samples.jsonl").open("x") as phase_log:
            while True:
                now = time.monotonic()
                for slot, value in slots.items():
                    if value is not None and value[1].poll() is not None:
                        ident, child = value
                        results[ident] = child.returncode
                        receipt = attempt_path(root, ident) / "attempt.json"
                        if child.returncode != 0 or not receipt.is_file() or read(receipt).get("valid") is not True:
                            child_failed = True
                        slots[slot] = None
                states = {value[0]: phase(attempt_path(root, value[0])) for value in slots.values() if value}
                sampling = "sampling" in states.values()
                if sampling:
                    last_sampling = now
                observed = list(gpu_rows(telemetry, uuid))
                if len(observed) > seen:
                    last_telemetry = now
                for timestamp, sample in observed[seen:]:
                    print(json.dumps({"timestamp": timestamp, "utilization_pct": sample,
                                      "utilization_interval": guard.observe(sample, sampling),
                                      "generation": states}), file=phase_log, flush=True)
                seen = len(observed)
                if monitor.poll() is not None or now - last_telemetry > 10:
                    reason = "telemetry_failed"
                    break
                if now - start >= 850:
                    reason = "bounded_wall_budget"
                    break
                if stop := guard.stop_reason(now, sampling):
                    reason = stop
                    break
                if guard.active_samples and last_sampling is not None and now - last_sampling >= 30:
                    reason = "refill_without_native_sampling"
                    break
                if not child_failed and not end_of_queue and now - start < 660:
                    for slot, value in slots.items():
                        if value is not None:
                            continue
                        item = next(pending, None)
                        if item is None:
                            end_of_queue = True
                            break
                        index, ident = item
                        child_env = environment(str(index), 1, snapshot, work, driver,
                                                short_tmp(temporary / str(index)))
                        bound = cpus[slot * 2:slot * 2 + 2]
                        argv = [sys.executable, "-B", str(runner), "--plan", str(paths["generation_plan"]),
                                "--activation", str(activation_paths[ident]), "--attempt-id", ident]
                        with (work / f"child-{index}.log").open("x") as log:
                            child = subprocess.Popen(affinity(bound) + argv, env=child_env, stdout=log,
                                                     stderr=subprocess.STDOUT, start_new_session=True)
                        slots[slot] = (ident, child)
                if not any(slots.values()):
                    reason = "children_drained" if child_failed else (
                        "queue_finished" if end_of_queue else "admission_deadline")
                    break
                time.sleep(0.25)
    finally:
        current = [value for value in slots.values() if value]
        terminate([*processes, *(child for _, child in current)])
        results.update({ident: child.returncode for ident, child in current})
        attempts = {}
        for ident in plan["attempt_ids"]:
            receipt = attempt_path(root, ident) / "attempt.json"
            valid = receipt.is_file() and results.get(ident) == 0 and read(receipt).get("valid") is True
            status = ("not_started" if ident not in results else
                      "valid" if valid else "started_failed")
            attempts[ident] = {"status": status, "exit_code": results.get(ident), "receipt_sha256":
                               hashlib.sha256(receipt.read_bytes()).hexdigest() if receipt.is_file() else None,
                               "valid": valid}
        report = {"status": "child_failure_admission_stopped" if child_failed else reason,
                  "drain_status": reason if child_failed else None, "gpu_uuid": uuid, "attempts": attempts,
                  "supervisor_started_unix": started_unix, "supervisor_finished_unix": time.time(),
                  "all_monitored_samples_pct": [value for _, value in gpu_rows(telemetry, uuid)],
                  "startup_samples_pct": guard.startup_samples, "active_samples_pct": guard.active_samples}
        (work / "pool-result.json").write_text(json.dumps(report, indent=2) + "\n")
    return 0 if reason == "queue_finished" and all(row["valid"] for row in attempts.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    plan = read(checked({"path": str(args.plan), "sha256": args.plan_sha256}))
    paths, root, activation_paths = verify(plan)
    if args.validate_only:
        print(json.dumps({"status": "bindings_verified_no_sampling", "calls": len(activation_paths)}))
    else:
        if plan["status"] != "parent_approved_bounded_supplementary_RFD4_pool" or any(
                read(paths[key])["status"] != "parent_approved_supplementary_generation"
                for key in ("adapted_activation", "pristine_activation")):
            raise ValueError("Exact parent pool approval required")
        signal.signal(signal.SIGTERM, lambda n, frame: sys.exit(128 + n))
        raise SystemExit(run(plan, paths, root, activation_paths))

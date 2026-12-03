#!/bin/bash
#SBATCH --job-name=retro-cascade-primary
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/ligandmpnn-primary-%j.log
set -euo pipefail
cd /mnt/data/u/hohndor/retro-gan
CONFIG=${1:?Reviewed batch configuration required}
CONFIG_SHA=${2:?Exact reviewed configuration SHA256 required}
SNAPSHOT="$PWD/outputs/source-audit/ligandmpnn-primary-available-v1"
RUNTIME="$PWD/outputs/envs/ligandmpnn-cpu-v1"
PY="$RUNTIME/.pixi/envs/default/bin/python"
RUN=outputs/matched-joint-rfd3-ligandmpnn-available-v1
PLAN=outputs/matched-joint-dispatch-final-v1/planned_attempts.json
PARENTS=outputs/ligandmpnn-primary-available-v1/parent_records.jsonl
printf '%s  %s\n' "$CONFIG_SHA" "$CONFIG" | sha256sum --strict --check
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="$PWD/work/ligandmpnn-primary/$SLURM_JOB_ID"
mkdir -p "$TMPDIR"

ATTEMPTS_TEXT=$("$PY" - "$CONFIG" "$SNAPSHOT" "$RUNTIME" "$PLAN" "$PARENTS" "$RUN" <<'PY'
import importlib.metadata
import json
from pathlib import Path
import sys

from retro_gan.models import joint_ligandmpnn as stage

config_path, snapshot, runtime, plan_path, parent_path, run = map(Path, sys.argv[1:])
def read(path):
    return json.loads(path.read_text())
def verified(ref):
    path = Path(ref["path"])
    if stage.file_sha(path) != ref["sha256"]:
        raise ValueError(f"Changed bound artifact: {path}")
    return path

config = read(config_path)
if config["status"] != "parent_review_candidate_cpu_only" or run.exists():
    raise ValueError("Expected an unopened parent-reviewed generation batch")
if verified(config["plan"]) != plan_path or verified(config["portable_parents"]) != parent_path:
    raise ValueError("Frozen plan or normalized parent path differs")
manifest = verified(config["snapshot_manifest"])
if manifest.resolve().parent != snapshot.resolve():
    raise ValueError("Wrong source snapshot")
for line in manifest.read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    verified({"path": str(snapshot / name), "sha256": digest})
ready = read(verified(config["runtime_ready"]))
for name, digest in ready["files"].items():
    verified({"path": str(runtime / name), "sha256": digest})
gate = read(verified(config["runtime_gate"]))
if gate["status"] != "CPU_import_and_weights_verified" or gate["python"] != sys.version:
    raise ValueError("Runtime gate identity differs")
for name, version in gate["packages"].items():
    if importlib.metadata.version(name) != version:
        raise ValueError(f"Runtime version changed: {name}")
stage.verify_release(Path(gate["imported_original_run"]).parent, Path(config["checkpoint"]["path"]),
                     verified(config["checkpoint_receipt"]))
plan = read(plan_path)
stage.validate_main_plan(plan)
if plan["protocol"]["downstream_stage"] != stage.LIGANDMPNN_STAGE_POLICY:
    raise ValueError("Fixed cascade policy differs")
rows = {row["design_id"]: row for row in plan["attempts"] + plan["monomer_attempts"]}
parents = [json.loads(line) for line in parent_path.read_text().splitlines()]
by_id = {row["design_id"]: row for row in parents}
if len(parents) != len(by_id) or len(parents) != 17:
    raise ValueError("Expected 17 distinct normalized parents")
reused = read(verified(config["reused_output"]))
reused_id = reused["design_id"]
if reused["valid"] is not True or reused_id != config["reused_attempt_id"]:
    raise ValueError("Expected the completed registered redesign")
if reused["parent_record_sha256"] != stage.record_sha(by_id[rows[reused_id]["parent_attempt_id"]]):
    raise ValueError("Existing redesign does not match the normalized parent record")
verified({"path": reused["structure_path"], "sha256": reused["structure_sha256"]})
verified({"path": reused["execution_receipt_path"], "sha256": reused["execution_receipt_sha256"]})
ids = []
for row in rows.values():
    if row.get("generator") != stage.CASCADE_METHOD or row.get("parent_attempt_id") not in by_id:
        continue
    parent = by_id[row["parent_attempt_id"]]
    stage.validate_parent_identity(parent, rows[parent["design_id"]], config["plan"]["sha256"],
                                   plan["protocol"]["rfd3na_sampling"]["steps"])
    verified({"path": parent["structure_path"], "sha256": parent["structure_sha256"]})
    if row["design_id"] != reused_id:
        ids.append(row["design_id"])
if ids != config["approved_attempt_ids"] or len(ids) != 16:
    raise ValueError("Expected the exact 16 remaining eligible redesigns")
print("\n".join(ids))
PY
)
mapfile -t ATTEMPTS <<< "$ATTEMPTS_TEXT"
mkdir "$RUN"
printf '%s\n' "${ATTEMPTS[@]}" > "$RUN/planned_attempt_ids.txt"
FAILED=0
for index in "${!ATTEMPTS[@]}"; do
    id="${ATTEMPTS[index]}"
    key=$(printf '%s' "$id" | sha256sum | cut -c 1-24)
    if /usr/bin/time -v -o "$RUN/$key.time.txt" "$PY" -m retro_gan.models.joint_ligandmpnn run \
        --source outputs/tools/ligandmpnn-26ec57ac \
        --checkpoint checkpoints/joint-codesign/ligandmpnn/ligandmpnn_v_32_010_25.pt \
        --checkpoint-receipt checkpoints/joint-codesign/ligandmpnn/manifest.json \
        --planned "$PLAN" --parent-records "$PARENTS" --attempt-id "$id" \
        --output "$RUN/$key" --threads 4 > "$RUN/$key.log" 2>&1; then
        if "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("valid") is True else 1)' "$RUN/$key/attempt.json"; then
            continue
        fi
    fi
    FAILED=1
    printf 'Planned redesign failed: %s\n' "$id" >&2
done
exit "$FAILED"

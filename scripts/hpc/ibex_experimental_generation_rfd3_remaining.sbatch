#!/bin/bash
#SBATCH --job-name=retro-exp-rfd3-remaining
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu101-16-l
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/experimental-generation-rfd3-remaining-%j.log
set -euo pipefail

ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
ACTIVATION=${1:?Reviewed activation required}
ACTIVATION_SHA=${2:?Exact activation SHA256 required}
SNAPSHOT=$(realpath outputs/source-audit/experimental-generation-rfd3-capacity-v2)
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
PLAN=outputs/experimental-generation-inventory-v1/generation_plan.json
printf '%s  %s\n' "$ACTIVATION_SHA" "$ACTIVATION" | sha256sum --strict --check
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export RFD3_LOW_MEMORY_MODE=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/experimental-generation-rfd3-remaining/$SLURM_JOB_ID"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na" XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$TMPDIR"

ATTEMPTS_TEXT=$("$PY" - "$SNAPSHOT" "$ACTIVATION" "$PLAN" <<'PY'
from pathlib import Path
import sys

sys.path.insert(0, str(Path(sys.argv[1]) / "scripts"))
from run_experimental_generation import MODELS, checked, read, validate_activation, validate_plan
from retro_gan.models.joint_benchmark import digest

activation, plan_path = read(sys.argv[2]), Path(sys.argv[3])
plan = validate_plan(read(plan_path))
root = Path(activation["output_root"])
pilot_id = f"experimental_fragments_v1:{MODELS[2]}:Eco8:joint:17"
pilot_path = root / digest(pilot_id)[:20] / "attempt.json"
pilot = read(checked(activation["completed_capacity_draw"]))
if read(pilot_path) != pilot or pilot["attempt_id"] != pilot_id or pilot["valid"] is not True:
    raise ValueError("The original completed capacity draw is required")
rows = [row for row in plan["native_calls"] if row["generator"] == MODELS[2] and row["attempt_id"] != pilot_id]
ids = [row["attempt_id"] for row in rows]
if len(ids) != 9 or ids != activation["approved_attempt_ids"]:
    raise ValueError("Expected the exact nine remaining RFD3 draws in plan order")
validate_activation(activation, plan_path, rows[0])
for row in rows:
    checked(activation["prepared_inputs"][row["input_task_id"]]["receipt"])
    if (root / digest(row["attempt_id"])[:20]).exists():
        raise ValueError(f"Existing draw preserved: {row['attempt_id']}")
print("\n".join(ids))
PY
)
mapfile -t ATTEMPTS <<< "$ATTEMPTS_TEXT"
GPU_UUID=$("$PY" - <<'PY'
import uuid

import torch

if torch.cuda.device_count() != 1:
    raise RuntimeError("Expected one allocated A100")
device = torch.cuda.get_device_properties(0)
if "A100" not in device.name or device.total_memory < 80_000_000_000:
    raise RuntimeError(f"Expected an A100 with at least 80 GB, got {device}")
print("GPU-" + str(uuid.UUID(str(device.uuid).removeprefix("GPU-"))))
PY
)
nvidia-smi --id="$GPU_UUID" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$TMPDIR/gpu.csv"
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$TMPDIR/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
FAILED=0
for index in "${!ATTEMPTS[@]}"; do
    RECEIPT="$TMPDIR/draw-$index.json"
    if /usr/bin/time -v -o "$TMPDIR/draw-$index-time.txt" "$PY" "$SNAPSHOT/scripts/run_experimental_generation.py" \
        --plan "$PLAN" --activation "$ACTIVATION" --attempt-id "${ATTEMPTS[index]}" | tee "$RECEIPT"; then
        if "$PY" -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get("valid") is True else 1)' "$RECEIPT"; then
            continue
        fi
    fi
    FAILED=1
    printf 'Planned draw failed: %s\n' "${ATTEMPTS[index]}" >&2
done
exit "$FAILED"

#!/bin/bash
#SBATCH --job-name=retro-exp-rfd3-capacity
#SBATCH --partition=gpu4
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu101-16-l
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/experimental-generation-rfd3-capacity-%j.log
set -euo pipefail

ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
ACTIVATION=${1:?Reviewed activation required}
ACTIVATION_SHA=${2:?Exact activation SHA256 required}
SNAPSHOT=$(realpath outputs/source-audit/experimental-generation-rfd3-capacity-v2)
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
PLAN=outputs/experimental-generation-inventory-v1/generation_plan.json
ATTEMPT=experimental_fragments_v1:released_RFD3NA_with_separately_declared_approved_compute_variant:Eco8:joint:17

printf '%s  %s\n' "$ACTIVATION_SHA" "$ACTIVATION" | sha256sum --strict --check
export PYTHONPATH="$SNAPSHOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export RFD3_LOW_MEMORY_MODE=0 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/experimental-generation-rfd3-capacity/$SLURM_JOB_ID"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na" XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
mkdir -p "$TMPDIR"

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
nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total \
  --format=csv -l 2 > "$TMPDIR/gpu-utilization.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true; wait "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$TMPDIR/resource-time.txt" "$PY" "$SNAPSHOT/scripts/run_experimental_generation.py" \
  --plan "$PLAN" --activation "$ACTIVATION" --attempt-id "$ATTEMPT" | tee "$TMPDIR/draw-result.json"
"$PY" - "$TMPDIR/draw-result.json" <<'PY'
import json
from pathlib import Path
import sys

if json.loads(Path(sys.argv[1]).read_text()).get("valid") is not True:
    raise SystemExit("The planned draw failed; inspect the retained attempt before further activation.")
PY

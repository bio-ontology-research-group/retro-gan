#!/bin/bash
#SBATCH --job-name=rf3-positive
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-positive-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT=${RF3_POSITIVE_SNAPSHOT:?Provide reviewed immutable snapshot path}
SNAPSHOT_SHA=${RF3_POSITIVE_SNAPSHOT_SHA:?Provide reviewed SHA256SUMS digest}
printf '%s  %s\n' "$SNAPSHOT_SHA" "$SNAPSHOT/SHA256SUMS" | sha256sum -c -
(cd "$SNAPSHOT" && sha256sum -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3-positive/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-positive"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS FOUNDRY_DEVICE
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RESOURCE="$ROOT/outputs/rf3-positive-5vht-v1/resource"
mkdir -p "$RESOURCE"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count() == 1
p = torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory >= 35_000_000_000
print(normalize_gpu_uuid(p.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RESOURCE/gpu.csv"
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RESOURCE/utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RESOURCE/time.txt" "$PY" "$SNAPSHOT/scripts/run_rf3_positive_control.py" predict --output outputs/rf3-positive-5vht-v1

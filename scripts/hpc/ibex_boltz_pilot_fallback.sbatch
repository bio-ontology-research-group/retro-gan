#!/bin/bash
#SBATCH --job-name=retro-boltz-pilot
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/boltz-pilot-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/boltz/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$ROOT/src"
mkdir -p "$TMPDIR" outputs/joint-boltz-panel-offline-v1/resource
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
assert 'A100' in props.name and props.total_memory>=35_000_000_000
print(normalize_gpu_uuid(props.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "outputs/joint-boltz-panel-offline-v1/resource/gpu-$SLURM_JOB_ID.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "outputs/joint-boltz-panel-offline-v1/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" scripts/run_boltz_panel.py --phase predict --selection pilot \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json \
 --cache checkpoints/boltz2 --output outputs/joint-boltz-panel-offline-v1
"$PY" scripts/run_boltz_panel.py --phase assess --selection pilot \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json \
 --cache checkpoints/boltz2 --output outputs/joint-boltz-panel-offline-v1

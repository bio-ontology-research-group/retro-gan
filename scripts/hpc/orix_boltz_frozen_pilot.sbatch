#!/bin/bash
#SBATCH --job-name=retro-boltz-pilot
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/boltz-pilot-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/predictors-a924388"
(cd "$SNAPSHOT" && echo "d0dfacfee7e1bdd11f0d10b4777bb117b90299d4db2842ff3bf2514f501260c8  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/boltz/tmp/$SLURM_JOB_ID"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONPATH="$SNAPSHOT/src"
mkdir -p "$TMPDIR" outputs/joint-boltz-panel-orix-v1/resource
PY="$ROOT/outputs/envs/boltz2-offline-v1/.pixi/envs/default/bin/python"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
assert 'H200' in props.name and props.total_memory>=130_000_000_000
print(normalize_gpu_uuid(props.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "outputs/joint-boltz-panel-orix-v1/resource/gpu-$SLURM_JOB_ID.csv" &
MONITOR_PID=$!
trap 'kill "$MONITOR_PID" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "outputs/joint-boltz-panel-orix-v1/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" "$SNAPSHOT/scripts/run_boltz_panel.py" --phase predict --selection pilot \
 --manifest data/structure_reference/boltz_panel_v1/manifest.json \
 --cache checkpoints/boltz2 --output outputs/joint-boltz-panel-orix-v1 \
 --settings "$SNAPSHOT/configs/joint_codesign/boltz_prediction_v1.json" \
 --quality-policy "$SNAPSHOT/configs/joint_codesign/boltz_quality_filter_v1.json"

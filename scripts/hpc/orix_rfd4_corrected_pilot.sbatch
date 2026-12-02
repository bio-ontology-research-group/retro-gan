#!/bin/bash
#SBATCH --job-name=retro-rfd4-pilot
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-pilot-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
PREPARED=${1:?Pass the successful CPU preflight directory}
SNAPSHOT="$ROOT/outputs/source-audit/rfd4-corrected-baseline-v2"
export PYTHONPATH="$SNAPSHOT"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4"
export TORCH_HOME="$XDG_CACHE_HOME/torch" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
PY="$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python"
RUN="outputs/joint-rfd4-pilot-$SLURM_JOB_ID"
mkdir -p "$RUN"
sha256sum scripts/hpc/orix_rfd4_corrected_pilot.sbatch "$SNAPSHOT/retro_gan/models/joint_rfd4_run.py" \
  "$SNAPSHOT/retro_gan/models/joint_rfd4.py" "$SNAPSHOT/retro_gan/models/joint_rfd4_invariance.py" \
  "$SNAPSHOT/retro_gan/models/joint_diffusion.py" "$PREPARED/receipt.json" "$PREPARED/input.cif" > "$RUN/source-sha256.txt"
gpu_uuid=$("$PY" - <<'PY'
import torch
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'H200' in p.name and p.total_memory>=40_000_000_000, (p.name,p.total_memory)
import re
uuid = str(p.uuid).removeprefix('GPU-')
assert re.fullmatch(r'[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}', uuid)
print('GPU-'+uuid.lower())
PY
)
nvidia-smi --id="$gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total \
  --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v "$PY" -m retro_gan.models.joint_rfd4_run run \
  --source outputs/tools/rfd4-db115afc \
  --bundle checkpoints/joint-codesign/rfd4 \
  --prepared "$PREPARED" --output "$RUN/design" --seed 17 --samples 1

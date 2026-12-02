#!/bin/bash
#SBATCH --job-name=retro-rf3-predict
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-controls-predict-%A_%a.log
#SBATCH --gres=gpu:a100:1
#SBATCH --array=0-5%1
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rf3-transfer-controls-54e03bfd"
printf '%s  %s\n' 'ad5710a509aca3b2f4555548398af7775ae172bc5942d610584aaf44aa14c43a' "$SNAPSHOT/SHA256SUMS" | sha256sum -c -
(cd "$SNAPSHOT" && sha256sum -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3-transfer/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-transfer"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN=outputs/joint-rf3-transfer-panel-v1
RUNNER="$SNAPSHOT/scripts/run_rf3_transfer_panel.py"
SETTINGS="$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json"
# Generic A100 can be 40 or 80 GB; do not claim an 80 GB request.
RESOURCE="$RUN/resource/predict-${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$RESOURCE"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=35_000_000_000,(p.name,p.total_memory)
print(normalize_gpu_uuid(p.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RESOURCE/gpu.csv"
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RESOURCE/utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
# One immutable draw per case; OOM or other failure is retained, never retried.
/usr/bin/time -v -o "$RESOURCE/time.txt" "$PY" "$RUNNER" predict --output "$RUN" --settings "$SETTINGS" --case-index "$SLURM_ARRAY_TASK_ID"

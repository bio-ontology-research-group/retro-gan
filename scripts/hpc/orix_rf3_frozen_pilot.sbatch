#!/bin/bash
#SBATCH --job-name=retro-rf3-pilot
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rf3-pilot-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source/predictors-a924388"
(cd "$SNAPSHOT" && echo "d0dfacfee7e1bdd11f0d10b4777bb117b90299d4db2842ff3bf2514f501260c8  SHA256SUMS" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
RUN=outputs/joint-rf3-input-orix-v1
mkdir -p "$RUN/resource"
gpu_uuid=$("$PY" - <<'PY'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
assert 'H200' in props.name and props.total_memory>=130_000_000_000
print(normalize_gpu_uuid(props.uuid))
PY
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$RUN/resource/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" "$SNAPSHOT/scripts/run_rf3_evaluator.py" --phase predict \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output "$RUN" \
 --settings "$SNAPSHOT/configs/joint_codesign/rf3_evaluation_v1.json"

#!/bin/bash
#SBATCH --job-name=retro-rf3-fixed10
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --array=0-9%1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu108-09-l
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-fixed10-%A_%a.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
PLAN=${3:-configs/hpc/rf3_fixed10_array_v1.json}
PLAN_SHA=${1:?Reviewed array plan SHA required}
SNAPSHOT_SHA=${2:?Reviewed dispatcher snapshot SHA required}
SNAPSHOT=${4:-outputs/source/rf3-fixed10-array-v1}
(cd "$SNAPSHOT" && printf '%s  SHA256SUMS\n' "$SNAPSHOT_SHA" | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
NATIVE=outputs/source-audit/rf3-transfer-controls-54e03bfd
(cd "$NATIVE" && echo 'ad5710a509aca3b2f4555548398af7775ae172bc5942d610584aaf44aa14c43a  SHA256SUMS' | sha256sum --quiet -c - && sha256sum --quiet -c SHA256SUMS)
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" | sha256sum --quiet -c -
export TMPDIR="$ROOT/work/rf3-fixed10/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3" LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-fixed10"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/$NATIVE/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS FOUNDRY_DEVICE
mkdir -p "$TMPDIR"
PY=outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python
RUN=$(/usr/bin/python3 - "$PLAN" "$SLURM_ARRAY_TASK_ID" <<'PYRUN'
import json,sys,os
p=json.load(open(sys.argv[1]));assert int(os.environ['SLURM_ARRAY_TASK_COUNT'])==p['array_task_count'];c=p['cases'][int(sys.argv[2])]['ledger_row']['commands']['predict'];print(c[c.index('--output')+1])
PYRUN
)
mkdir -p "$RUN/resource"
gpu_uuid=$("$PY" - <<'PYGPU'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
p=torch.cuda.get_device_properties(0)
assert 'A100' in p.name and p.total_memory>=75_000_000_000,(p.name,p.total_memory)
print(normalize_gpu_uuid(p.uuid))
PYGPU
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 2 > "$RUN/resource/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" "$SNAPSHOT/scripts/hpc/run_rf3_fixed_panel_case.py" --phase predict --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --task "$SLURM_ARRAY_TASK_ID"

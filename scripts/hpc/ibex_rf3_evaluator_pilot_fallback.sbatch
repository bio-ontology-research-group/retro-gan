#!/bin/bash
#SBATCH --job-name=retro-rf3-pilot
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-pilot-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rf3/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/src:$ROOT/outputs/envs/rf3-structure-deps"
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
RUN=outputs/joint-rf3-input-ibex-cached-v1
mkdir -p "$RUN/resource"
gpu_uuid=$("$PY" - <<'PY'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count()==1
props=torch.cuda.get_device_properties(0)
assert 'A100' in props.name and props.total_memory>=35_000_000_000
print(normalize_gpu_uuid(props.uuid))
PY
)
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 10 > "$RUN/resource/gpu-$SLURM_JOB_ID.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v -o "$RUN/resource/time-$SLURM_JOB_ID.txt" \
 "$PY" scripts/run_rf3_evaluator.py --phase predict \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output "$RUN"
"$PY" scripts/run_rf3_evaluator.py --phase assess \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output "$RUN" \
 --native-panel data/structure_reference/transfer_panel_v1/manifest.json --native-case Ec83_development \
 --reference-observed-atoms data/structure_reference/transfer_panel_v1/Ec83_development/observed_target_atoms.jsonl

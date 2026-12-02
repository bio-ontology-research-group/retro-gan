#!/bin/bash
#SBATCH --job-name=retro-gen-grid
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/generator-grid-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps:$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp"
mkdir -p "$TMPDIR" "outputs/generator-grid-$SLURM_JOB_ID"
PYTHON=/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python
PREPARED="$ROOT/data/benchmark/full5518_tokenized_v1"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py scripts/run_generator_grid.py configs/generator_seed17_remaining.json "$PREPARED/manifest.json"
allocated_uuid=$("$PYTHON" -c 'import torch; from retro_gan.models.embeddings import normalize_gpu_uuid; assert torch.cuda.device_count() == 1; print(normalize_gpu_uuid(torch.cuda.get_device_properties(0).uuid))')
resolved_uuid=$(nvidia-smi --id="$allocated_uuid" --query-gpu=uuid --format=csv,noheader)
if [[ "${resolved_uuid,,}" != "${allocated_uuid,,}" ]]; then
  echo 'GPU UUID lookup mismatch' >&2
  exit 1
fi
nvidia-smi --id="$allocated_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used --format=csv -l 2 > "outputs/generator-grid-$SLURM_JOB_ID/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
# Exactly five outstanding real validation candidates; completed pilot is reused.
"$PYTHON" scripts/run_generator_grid.py --plan configs/generator_seed17_remaining.json \
  --prepared "$PREPARED" --checkpoint checkpoints/rnatranslator \
  --output "outputs/generator-grid-$SLURM_JOB_ID/runs" --device cuda --threads 8

#!/bin/bash
#SBATCH --job-name=retro-embed-pilot
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/encoder-pilot-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/tmp"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$ROOT/outputs/encoder-pilot-$SLURM_JOB_ID"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum src/retro_gan/models/embeddings.py scripts/embed_pairs.py data/processed/natural_pairs.jsonl
PYTHON=/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python
# Resolve the UUID inside CUDA's allocation mapping; do not monitor other jobs.
allocated_uuid=$("$PYTHON" -c 'import torch; from retro_gan.models.embeddings import normalize_gpu_uuid; assert torch.cuda.device_count() == 1; print(normalize_gpu_uuid(torch.cuda.get_device_properties(0).uuid))')
if [[ "$allocated_uuid" != GPU-* ]]; then
  echo "Cannot resolve exactly one allocated GPU UUID" >&2
  exit 1
fi
resolved_uuid=$(nvidia-smi --id="$allocated_uuid" --query-gpu=uuid --format=csv,noheader)
if [[ "${resolved_uuid,,}" != "${allocated_uuid,,}" ]]; then
  echo "GPU UUID lookup mismatch" >&2
  exit 1
fi
printf 'Allocated GPU UUID: %s\n' "$allocated_uuid"
# Record allocated-device telemetry while the actual finite workload runs.
# No work repetitions or artificial kernels are used to increase utilization.
nvidia-smi --id="$allocated_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used --format=csv -l 2 > "$ROOT/outputs/encoder-pilot-$SLURM_JOB_ID/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python scripts/embed_pairs.py \
    --pairs data/processed/natural_pairs.jsonl \
    --output "outputs/encoder-pilot-$SLURM_JOB_ID/embeddings.npz" \
    --rt-checkpoint checkpoints/esm2_t30_150M_UR50D.pt \
    --rna-checkpoint checkpoints/RNA-FM_pretrained.pth \
    --max-tokens 16384 --precision float16 --warmup-batches 1 \
    --allow-partial-proteins

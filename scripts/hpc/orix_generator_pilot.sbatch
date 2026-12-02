#!/bin/bash
#SBATCH --job-name=retro-gen-pilot
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/generator-pilot-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
: "${PREPARED:?Set PREPARED to the reviewed frozen CPU-tokenized data directory}"
: "${SMOKE_RECEIPT:?Set SMOKE_RECEIPT to the successful CPU loader receipt}"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps:$ROOT/deps${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp"
mkdir -p "$TMPDIR" "outputs/generator-pilot-$SLURM_JOB_ID"
PYTHON=/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python
"$PYTHON" -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"] == "passed"' "$SMOKE_RECEIPT"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py "$PREPARED/manifest.json" "$SMOKE_RECEIPT"
allocated_uuid=$("$PYTHON" -c 'import torch; from retro_gan.models.embeddings import normalize_gpu_uuid; assert torch.cuda.device_count() == 1; print(normalize_gpu_uuid(torch.cuda.get_device_properties(0).uuid))')
resolved_uuid=$(nvidia-smi --id="$allocated_uuid" --query-gpu=uuid --format=csv,noheader)
if [[ "${resolved_uuid,,}" != "${allocated_uuid,,}" ]]; then
  echo 'GPU UUID lookup mismatch' >&2
  exit 1
fi
nvidia-smi --id="$allocated_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used --format=csv -l 2 > "outputs/generator-pilot-$SLURM_JOB_ID/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
# Optional useful frozen-encoder extraction for this same reviewed model view.
# Files were downloaded and prepared before allocation; CPU head fitting is separate.
if [[ -n "${MODEL_PAIRS:-}" ]]; then
  "$PYTHON" -c 'import json,sys; from retro_gan.models.generator_data import file_sha; assert file_sha(sys.argv[1]) == json.load(open(sys.argv[2]))["pairs_sha256"]' "$MODEL_PAIRS" "$PREPARED/manifest.json"
  date -u +'%Y-%m-%dT%H:%M:%SZ embedding_start' >> "outputs/generator-pilot-$SLURM_JOB_ID/phase-times.txt"
  "$PYTHON" scripts/embed_pairs.py --pairs "$MODEL_PAIRS" \
    --output "outputs/generator-pilot-$SLURM_JOB_ID/embeddings.npz" \
    --rt-checkpoint checkpoints/esm2_t30_150M_UR50D.pt \
    --rna-checkpoint checkpoints/RNA-FM_pretrained.pth \
    --max-tokens 16384 --precision bfloat16 --warmup-batches 1 --allow-partial-proteins
  date -u +'%Y-%m-%dT%H:%M:%SZ embedding_end' >> "outputs/generator-pilot-$SLURM_JOB_ID/phase-times.txt"
fi
# First genuine 1e-4 grid candidate. Stop on validation plateau or 30 epochs.
date -u +'%Y-%m-%dT%H:%M:%SZ training_start' >> "outputs/generator-pilot-$SLURM_JOB_ID/phase-times.txt"
"$PYTHON" scripts/rna_generator.py train --prepared "$PREPARED" \
  --checkpoint checkpoints/rnatranslator --output "outputs/generator-pilot-$SLURM_JOB_ID/train" \
  --device cuda --threads 8 --batch-size 64 --accumulation-steps 1 \
  --learning-rates 0.0001 --epochs 30 --patience 3 \
  --condition protein --seed 17
date -u +'%Y-%m-%dT%H:%M:%SZ training_end' >> "outputs/generator-pilot-$SLURM_JOB_ID/phase-times.txt"

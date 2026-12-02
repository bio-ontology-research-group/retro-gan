#!/bin/bash
#SBATCH --job-name=retro-gen-assessment
#SBATCH --partition=pi-hohndor
#SBATCH --qos=pi-hohndor
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/generator-assessment-%j.log
set -euo pipefail
phase=${1:?usage: sbatch SCRIPT evaluate|generate}
case "$phase" in
  evaluate) variants=(pretrained protein null family) ;;
  generate) variants=(pretrained null family protein-shuffled) ;;
  *) echo "Unsupported phase: $phase" >&2; exit 2 ;;
esac
ROOT=/mnt/data/u/hohndor/retro-gan
PYTHON=/home/hohndor/pixi-envs/gspa-glm/.pixi/envs/default/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps:$ROOT/deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "outputs/generator-assessment-$SLURM_JOB_ID"
RUN="outputs/generator-assessment-$SLURM_JOB_ID"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum scripts/hpc/orix_generator_assessment.sbatch scripts/evaluate_generate_main.py \
  src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py > "$RUN/source-sha256.txt"
gpu_uuid=$("$PYTHON" - <<'PY'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count() == 1, 'Exactly one allocated GPU required'
props = torch.cuda.get_device_properties(0)
assert props.total_memory >= 40_000_000_000, 'At least 40 GB physical GPU memory required'
assert torch.cuda.is_bf16_supported(), 'BF16-capable GPU required'
print(normalize_gpu_uuid(props.uuid))
PY
)
test "$(nvidia-smi --id="$gpu_uuid" --query-gpu=uuid --format=csv,noheader | tr -d '[:space:]')" = "$gpu_uuid"
nvidia-smi --id="$gpu_uuid" --query-gpu=name,uuid,memory.total,driver_version --format=csv > "$RUN/gpu.csv"
nvidia-smi --id="$gpu_uuid" --query-gpu=timestamp,index,uuid,utilization.gpu,memory.used,memory.total \
  --format=csv -l 2 > "$RUN/gpu-utilization.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true' EXIT
/usr/bin/time -v "$PYTHON" scripts/evaluate_generate_main.py \
  --phase "$phase" --variants "${variants[@]}" \
  --prepared data/benchmark/full5518_tokenized_v1 \
  --checkpoint checkpoints/rnatranslator \
  --selections outputs/generator-selections-full5518-v1 \
  --protein-adapter outputs/generator-pilot-432059/train/lr_1e-04/best \
  --null-adapter outputs/generator-grid-432097/runs/null/lr_1e-04/best \
  --family-adapter outputs/generator-grid-432097/runs/family/lr_1e-04/best \
  --output outputs/generator-evaluation-full5518-v1 \
  --device cuda --batch-size 64 --threads 8

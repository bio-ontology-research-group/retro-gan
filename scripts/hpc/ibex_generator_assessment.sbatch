#!/bin/bash
#SBATCH --job-name=retro-gen-assessment
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --gres=gpu:a100:1
#SBATCH --nodelist=gpu109-09-l
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/generator-assessment-%j.log
set -euo pipefail
# IBEX routes normal batch GPU requests to the eligible GPU partitions itself.
phase=${1:?usage: sbatch SCRIPT evaluate|generate}
case "$phase" in
  evaluate) variants=(pretrained protein null family) ;;
  generate) variants=(pretrained null family protein-shuffled) ;;
  *) echo "Unsupported phase: $phase" >&2; exit 2 ;;
esac
ROOT=/ibex/scratch/projects/c2014/retro-gan
PYTHON=/ibex/scratch/projects/c2014/rob/miniconda3/envs/esmfold_hf/bin/python
cd "$ROOT"
export PYTHONPATH="$ROOT/src:$ROOT/generator-deps"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$ROOT/work/tmp/$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "outputs/generator-assessment-$SLURM_JOB_ID"
RUN="outputs/generator-assessment-$SLURM_JOB_ID"
date -u +'%Y-%m-%dT%H:%M:%SZ'
sha256sum scripts/hpc/ibex_generator_assessment.sbatch scripts/evaluate_generate_main.py \
  src/retro_gan/models/generator.py src/retro_gan/models/generator_data.py > "$RUN/source-sha256.txt"
gpu_uuid=$("$PYTHON" - <<'PY'
import torch
from retro_gan.models.embeddings import normalize_gpu_uuid
assert torch.cuda.device_count() == 1, 'Exactly one allocated GPU required'
props = torch.cuda.get_device_properties(0)
assert props.total_memory >= 80_000_000_000, 'At least 80 GB physical GPU memory required'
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

#!/bin/bash
#SBATCH --job-name=retro-rf3-fixed10-assess
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-fixed10-assess-%j.log
# Submit afterany on the whole plan-declared GPU array, not just one element.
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
export TMPDIR="$ROOT/work/rf3-fixed10-assess/$SLURM_JOB_ID"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$ROOT/$NATIVE/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
unset LOCAL_MSA_DIRS FOUNDRY_DEVICE
mkdir -p "$TMPDIR"
ASSESSMENT_OUTPUT=${5:-outputs/joint-rf3-fixed10-assessment-v1}
PY=outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python
"$PY" "$SNAPSHOT/scripts/hpc/run_rf3_fixed_panel_case.py" --phase assess --plan "$PLAN" --plan-sha256 "$PLAN_SHA" --output "$ASSESSMENT_OUTPUT"

#!/bin/bash
#SBATCH --job-name=rf3-positive-input
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rf3-positive-input-%j.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
SNAPSHOT=${RF3_POSITIVE_SNAPSHOT:?Provide reviewed immutable snapshot path}
SNAPSHOT_SHA=${RF3_POSITIVE_SNAPSHOT_SHA:?Provide reviewed SHA256SUMS digest}
printf '%s  %s\n' "$SNAPSHOT_SHA" "$SNAPSHOT/SHA256SUMS" | sha256sum -c -
(cd "$SNAPSHOT" && sha256sum -c SHA256SUMS)
export TMPDIR="$ROOT/work/rf3-positive/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3-positive"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$SNAPSHOT/src:$ROOT/outputs/envs/rf3-structure-deps"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=""
unset LOCAL_MSA_DIRS FOUNDRY_DEVICE
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na-cached-v2/.pixi/envs/default/bin/python"
"$PY" "$SNAPSHOT/scripts/run_rf3_positive_control.py" prepare --output outputs/rf3-positive-5vht-v1

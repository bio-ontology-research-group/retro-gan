#!/bin/bash
#SBATCH --job-name=retro-rfd3na-input
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd3na-input-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd3na/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd3na"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd3na"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR"
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" scripts/joint_retron.py preflight \
  --prepared configs/joint_codesign/synthetic_40rna_80protein_v2 \
  --source outputs/tools/foundry-1acc43ad \
  --checkpoint checkpoints/joint-codesign/rfd3na/rfd3na-1190.ckpt \
  --checkpoint-receipt checkpoints/joint-codesign/rfd3na/manifest.json \
  --output "outputs/joint-rfd3na-preflight-$SLURM_JOB_ID"

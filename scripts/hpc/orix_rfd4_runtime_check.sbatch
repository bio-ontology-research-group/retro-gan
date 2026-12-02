#!/bin/bash
#SBATCH --job-name=retro-rfd4-config
#SBATCH --partition=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-config-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
SNAPSHOT="$ROOT/outputs/source-audit/rfd4-diagnostics-40e097c8"
export PYTHONPATH="$SNAPSHOT" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" CUDA_VISIBLE_DEVICES=''
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
/usr/bin/time -v outputs/envs/rfd4/.pixi/envs/default/bin/python \
  "$SNAPSHOT/smoke_joint_rfd4_runtime_config.py" \
  --source outputs/tools/rfd4-db115afc --bundle checkpoints/joint-codesign/rfd4 \
  --overrides outputs/joint-rfd4-pilot-432999/design/native_overrides.json \
  --output "outputs/joint-rfd4-runtime-check-$SLURM_JOB_ID"

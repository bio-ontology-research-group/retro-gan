#!/bin/bash
#SBATCH --job-name=retro-rfd4-backward
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-backward-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$ROOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR"
"$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python" scripts/smoke_joint_rfd4_backward.py \
 --source outputs/tools/rfd4-db115afc --bundle checkpoints/joint-codesign/rfd4 \
 --prepared outputs/joint-rfd4-preflight-432730 \
 --output "outputs/joint-rfd4-backward-$SLURM_JOB_ID" --threads 8

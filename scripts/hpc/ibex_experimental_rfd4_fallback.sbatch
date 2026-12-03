#!/bin/bash
#SBATCH --job-name=retro-rfd4-supp-ibex
#SBATCH --partition=gpu4
#SBATCH --account=pi-hohndor
#SBATCH --constraint=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/rfd4-supp-ibex-%A_%a.log
set -euo pipefail
cd /ibex/scratch/projects/c2014/retro-gan
PLAN=${1:?Approved IBEX fallback plan required}
PLAN_SHA=${2:?Approved plan hash required}
printf '%s  %s\n' "$PLAN_SHA" "$PLAN" | sha256sum --strict -c -
runner=$(jq -r .refs.runner.path "$PLAN")
jq -r '.refs.runner|"\(.sha256)  \(.path)"' "$PLAN" | sha256sum --strict -c -
snapshot=$(dirname "$(jq -r .refs.snapshot.path "$PLAN")")
export PYTHONPATH="$(realpath "$snapshot")/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TMPDIR="/ibex/scratch/projects/c2014/rgt/$SLURM_JOB_ID"
(( ${#TMPDIR} <= 45 ))
umask 077
mkdir -p "$(dirname "$TMPDIR")"
mkdir "$TMPDIR"
export LOCAL_DRIVE_MOUNT="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache"
exec outputs/envs/rfd4-cached-v2/.pixi/envs/default/bin/python -B "$runner" --plan "$PLAN" \
    --plan-sha256 "$PLAN_SHA" --task "${SLURM_ARRAY_TASK_ID:?Array task required}"

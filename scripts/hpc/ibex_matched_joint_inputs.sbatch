#!/bin/bash
#SBATCH --job-name=retro-matched-inputs
#SBATCH --partition=batch
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --array=0-7%1
#SBATCH --output=/ibex/scratch/projects/c2014/retro-gan/logs/matched-inputs-%A_%a.log
set -euo pipefail
ROOT=/ibex/scratch/projects/c2014/retro-gan
cd "$ROOT"
PLAN=configs/hpc/matched-joint-input-preparation-v1.json
printf '%s  %s\n' 'dd533f9e6c28feafe6634c80390563cfd054bd43931e0be55b181927022825b7' "$PLAN" | sha256sum -c -
SNAPSHOT="$ROOT/outputs/source-audit/matched-input-prep-v1"
printf '%s  %s\n' 'eabb5f80fb97f01b602cdcbf9be8cdb3c89de36dbbb3f68044393458c3e986ce' "$SNAPSHOT/prepare_matched_joint_inputs.py" | sha256sum -c -
export PYTHONPATH="$SNAPSHOT" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
export TMPDIR="$ROOT/work/matched-inputs/$SLURM_JOB_ID" LOCAL_DRIVE_MOUNT="$ROOT/work/matched-inputs"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
mkdir -p "$TMPDIR"
/usr/bin/time -v python3 "$SNAPSHOT/prepare_matched_joint_inputs.py" --plan "$PLAN" --case-index "$SLURM_ARRAY_TASK_ID"

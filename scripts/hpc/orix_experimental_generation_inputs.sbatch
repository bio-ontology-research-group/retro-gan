#!/bin/bash
#SBATCH --job-name=retro-exp-gen-inputs
#SBATCH --partition=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --qos=cpu-only
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/experimental-generation-inputs-%j.log
set -euo pipefail
cd /mnt/data/u/hohndor/retro-gan
CONFIG=${1:?Reviewed active CPU config}
CONFIG_SHA=${2:?Exact CPU config SHA256}
export CUDA_VISIBLE_DEVICES='' PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export TMPDIR="$PWD/work/experimental-generation-inputs/$SLURM_JOB_ID"
export LOCAL_DRIVE_MOUNT="$PWD/work/experimental-generation-inputs" XDG_CACHE_HOME="$PWD/outputs/cache/rfd4"
mkdir -p "$TMPDIR"
SNAPSHOT="$PWD/outputs/source-audit/experimental-generation-inputs-v1"
export PYTHONPATH="$SNAPSHOT/src"
/usr/bin/time -v -o "$TMPDIR/resource-time.txt" outputs/envs/rfd4/.pixi/envs/default/bin/python \
 "$SNAPSHOT/scripts/prepare_experimental_generation_inputs.py" --config "$CONFIG" --config-sha256 "$CONFIG_SHA"

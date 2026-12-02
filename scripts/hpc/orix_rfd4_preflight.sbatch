#!/bin/bash
#SBATCH --job-name=retro-rfd4-input
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rfd4-input-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export PYTHONPATH="$ROOT/src" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TMPDIR="$ROOT/work/rfd4/tmp" LOCAL_DRIVE_MOUNT="$ROOT/work/rfd4"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rfd4" HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR"
"$ROOT/outputs/envs/rfd4/.pixi/envs/default/bin/python" -m retro_gan.models.joint_rfd4 preflight \
 --source outputs/tools/rfd4-db115afc --bundle checkpoints/joint-codesign/rfd4 \
 --scaffold data/structure_reference/pilot_9e8z/input.pdb \
 --output "outputs/joint-rfd4-preflight-$SLURM_JOB_ID" --threads 2

#!/bin/bash
#SBATCH --job-name=retro-rf3-input
#SBATCH --partition=cpu-only
#SBATCH --qos=cpu-only
#SBATCH --account=pi-hohndor
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/mnt/data/u/hohndor/retro-gan/logs/rf3-input-%j.log
set -euo pipefail
ROOT=/mnt/data/u/hohndor/retro-gan
cd "$ROOT"
export TMPDIR="$ROOT/work/rf3/tmp/$SLURM_JOB_ID"
export XDG_CACHE_HOME="$ROOT/outputs/cache/rf3"
export LOCAL_DRIVE_MOUNT="$ROOT/work/rf3"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$ROOT/src"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset LOCAL_MSA_DIRS
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"
PY="$ROOT/outputs/envs/rfd3na/.pixi/envs/default/bin/python"
"$PY" scripts/run_rf3_evaluator.py --phase prepare \
 --source outputs/tools/foundry-1acc43ad --bundle checkpoints/joint-codesign/rf3 \
 --input data/structure_reference/transfer_panel_v1/Ec83_development/native_binary.yaml \
 --name Ec83_development --output "outputs/joint-rf3-input-$SLURM_JOB_ID"
